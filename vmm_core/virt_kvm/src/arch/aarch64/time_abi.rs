// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! ARM KVM CPU and architectural counter readback for cold boots.

use super::Kvm;
use super::KvmError;
use super::KvmPartitionInner;
use super::sys_reg64;
use aarch64defs::SystemReg;
use aarch64defs::SystemRegEncoding;
use cpu_profile::aarch64::CpuIdRegister;
use cpu_profile::aarch64::Fingerprint;
use virt::time_abi::BackendPreflight;
use virt::time_abi::TimeAbiBackend;
use virt::time_abi::TimeAbiCode;
use virt::time_abi::TimeAbiConfig;
use virt::time_abi::TimeAbiError;
use virt::time_abi::aarch64::CounterReading;

const MIDR: SystemReg = SystemReg(SystemRegEncoding::make(3, 0, 0, 0, 0));
// The Linux UAPI historically swapped the encodings for CNT and CVAL.
const TIMER_CNT: u64 = sys_reg64(SystemReg::CNTV_CVAL_EL0);

impl Kvm {
    pub(super) fn ipa_size(&self) -> Result<u8, KvmError> {
        Ok(
            match self
                .kvm
                .check_extension(super::KVM_CAP_ARM_VM_IPA_SIZE)
                .map_err(kvm::Error::CheckExtension)?
            {
                v if v > 0 => v as u8,
                _ => 40,
            },
        )
    }

    /// Probe an initialized, never-run vCPU with the same features as the guest.
    pub fn cpu_fingerprint(&self) -> Result<Fingerprint, KvmError> {
        let mut vm = self.kvm.new_vm(kvm::VmType::Default)?;
        vm.add_vp(0)?;
        let vp = vm.vp(0);
        let registers = cpu_profile::aarch64::id_registers()
            .map(|register| {
                Ok(CpuIdRegister {
                    register,
                    mask: u64::MAX,
                    value: vp.get_reg64(sys_reg64(register))?,
                })
            })
            .collect::<Result<Vec<_>, kvm::Error>>()?;
        Ok(Fingerprint {
            midr: vp.get_reg64(sys_reg64(MIDR))?,
            registers,
            // KVM virtualizes the counter offset, not the architectural rate.
            counter_hz: safe_intrinsics::read_cntfrq_el0(),
            backend_usable_gpa_bits: self.ipa_size()?.into(),
        })
    }
}

pub(crate) struct KvmTimeAbi {
    pub(super) config: TimeAbiConfig,
    pub(super) ipa_size: u8,
}

pub(super) fn configure(
    vm: &kvm::Partition,
    count: u32,
    config: &TimeAbiConfig,
) -> Result<(), KvmError> {
    if count != 1 {
        return Err(unsupported("ARM KVM time sampling requires one vCPU").into());
    }
    config.validate()?;
    config
        .cpu_profile
        .validate()
        .map_err(|e| unsupported(e.to_string()))?;
    // KVM can advertise EL2/EL3 even without nested virtualization. Hide only
    // those levels; admission checks all effective IDs before the first run.
    let vp = vm.vp(0);
    let pfr = sys_reg64(SystemReg::ID_AA64PFR0_EL1);
    let raw = vp.get_reg64(pfr)?;
    if raw & 0xff00 != 0 {
        vp.set_reg64(pfr, raw & !0xff00)?;
    }
    Ok(())
}

fn unsupported(message: impl Into<String>) -> TimeAbiError {
    TimeAbiError::new(TimeAbiCode::ProfileUnsupported, message)
}

impl TimeAbiBackend for KvmPartitionInner {
    fn configuration(&self) -> &TimeAbiConfig {
        &self.time_abi.as_ref().expect("configured time ABI").config
    }

    fn preflight(&self) -> Result<BackendPreflight, TimeAbiError> {
        let state = self
            .time_abi
            .as_ref()
            .ok_or_else(|| unsupported("missing KVM time ABI"))?;
        let config = &state.config;
        let midr = self.read_cpu_id_register(MIDR)?;
        if !config.cpu_profile.model.matches(midr) {
            return Err(unsupported(format!("unexpected KVM guest MIDR {midr:#x}")));
        }
        let counter_hz = safe_intrinsics::read_cntfrq_el0();
        if counter_hz != config.counter_hz {
            return Err(unsupported("KVM architectural timer frequency changed"));
        }
        let effective_parange =
            (self.read_cpu_id_register(SystemReg::ID_AA64MMFR0_EL1)? & 15) as u8;
        if cpu_profile::aarch64::physical_address_bits(effective_parange)
            != Some(config.cpu_profile.physical_address_bits)
            || u32::from(state.ipa_size) != config.backend_usable_gpa_bits
            || state.ipa_size != config.cpu_profile.physical_address_bits
        {
            return Err(unsupported(format!(
                "KVM IPA width {} or guest PARange {effective_parange} differs from profile",
                state.ipa_size
            )));
        }
        self.read_active_counter()?;
        Ok(BackendPreflight {
            counter_hz,
            physical_address_bits: state.ipa_size.into(),
            effective_parange,
            // KVM exposes architectural processor feature registers, not WHP banks.
            feature_banks: [
                self.read_cpu_id_register(SystemReg::ID_AA64PFR0_EL1)?,
                self.read_cpu_id_register(SystemReg::ID_AA64PFR1_EL1)?,
            ],
        })
    }

    fn read_cpu_id_register(&self, register: SystemReg) -> Result<u64, TimeAbiError> {
        self.kvm
            .vp(0)
            .get_reg64(sys_reg64(register))
            .map_err(|e| unsupported(format!("reading KVM {register:?}: {e}")))
    }

    fn read_active_counter(&self) -> Result<CounterReading, TimeAbiError> {
        let ticks = self.kvm.vp(0).get_reg64(TIMER_CNT).map_err(|e| {
            TimeAbiError::new(
                TimeAbiCode::ProfileTimeBits,
                format!("reading KVM virtual counter: {e}"),
            )
        })?;
        // Cold boots only: KVM time runs continuously and reset is unsupported.
        Ok(CounterReading { ticks, epoch: 0 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires native ARM64 KVM"]
    fn native_arm_probe() {
        let kvm = Kvm::new().unwrap();
        let fp = kvm.cpu_fingerprint().unwrap();
        let config = TimeAbiConfig {
            cpu_profile: cpu_profile::aarch64::select("host", &fp).unwrap(),
            counter_hz: fp.counter_hz,
            backend_usable_gpa_bits: fp.backend_usable_gpa_bits,
        };
        assert_ne!(fp.counter_hz, 0);
        let mut vm = kvm.kvm.new_vm(kvm::VmType::Default).unwrap();
        vm.add_vp(0).unwrap();
        let before = vm.vp(0).get_reg64(TIMER_CNT).unwrap();
        configure(&vm, 1, &config).unwrap();
        for field in &config.cpu_profile.id_registers {
            assert_eq!(
                vm.vp(0).get_reg64(sys_reg64(field.register)).unwrap(),
                field.value
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
        assert!(vm.vp(0).get_reg64(TIMER_CNT).unwrap() > before);
    }
}
