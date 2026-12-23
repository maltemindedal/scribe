//! No SIMD kernel calls a helper or an intrinsic for each register.
//!
//! The compiler inlines a `#[target_feature]` function only into one that has
//! those features too. A caller without them can compile, gives the right
//! numbers and is several times slower, so no other test finds it.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test code: a failed unwrap is the test failing"
)]

/// The module of this platform, and text that is in every one of its kernels
/// that uses the wide registers.
#[cfg(target_arch = "aarch64")]
const MODULE: (&str, &str) = ("neon", ".4s");
#[cfg(target_arch = "x86_64")]
const MODULE: (&str, &str) = ("avx2", "%ymm");

/// The functions of `module` in `assembly`, with their instructions.
fn functions<'a>(assembly: &'a str, module: &str) -> Vec<(&'a str, Vec<&'a str>)> {
    // Both ways to mangle `kernels::neon::dot` contain this.
    let path = format!("7kernels{}{module}", module.len());
    let mut functions: Vec<(&str, Vec<&str>)> = Vec::new();
    let mut inside = false;
    for line in assembly.lines() {
        if let Some((label, _)) = line.split_once(':')
            && !line.starts_with([' ', '\t', '.', '#', ';'])
        {
            // A local label is a place in the function before it.
            if !label.starts_with(['L', 'l']) {
                inside = label.contains(&path);
                if inside {
                    functions.push((label, Vec::new()));
                }
            }
        } else if inside && !line.trim_start().starts_with('.') {
            functions.last_mut().unwrap().1.push(line.trim());
        }
    }
    // The table is data.
    functions.retain(|(name, _)| !name.contains("KERNELS"));
    functions
}

/// The instructions that name a function of `module`, an intrinsic, or the
/// library function that stands in for a fused multiply-add.
fn calls<'a>(assembly: &'a str, module: &str) -> Vec<(&'a str, &'a str)> {
    let helper = format!("7kernels{}{module}", module.len());
    let is_call = |line: &str| {
        // The mnemonic is not part of the name: `fmadd` is what we want to see.
        let operands = line.split_once(char::is_whitespace).map_or("", |(_, o)| o);
        [helper.as_str(), "9core_arch", "fma"]
            .iter()
            .any(|name| operands.contains(name))
    };
    functions(assembly, module)
        .into_iter()
        .flat_map(|(name, lines)| lines.into_iter().map(move |line| (name, line)))
        .filter(|(_, line)| is_call(line))
        .collect()
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[test]
fn every_helper_is_inlined_into_its_kernel() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let file = dir.join("kernels.s");
    // Cargo does not know this file, so it would not write it again for a crate
    // that it has built before.
    let target = dir.join("codegen");
    if target.exists() {
        std::fs::remove_dir_all(&target).unwrap();
    }
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let out = std::process::Command::new(cargo)
        .args(["rustc", "--locked", "--offline", "--release", "--lib"])
        .arg("--target-dir")
        .arg(target)
        .args(["--", "--emit"])
        .arg(format!("asm={}", file.display()))
        // Only the last crate is compiled to instructions with it.
        .env("CARGO_PROFILE_RELEASE_LTO", "off")
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let assembly = std::fs::read_to_string(file).unwrap();

    let (module, wide) = MODULE;
    let functions = functions(&assembly, module);
    for kernel in [
        "3exp",
        "7softmax",
        "4silu",
        "6swiglu",
        "8rms_norm",
        "4rope",
        "4axpy",
        "3dot",
        "7dot_f16",
        "6matvec",
    ] {
        let found = functions.iter().find(|(name, _)| name.contains(kernel));
        let (_, lines) = found.unwrap_or_else(|| panic!("{kernel} is not in the assembly"));
        assert!(lines.iter().any(|line| line.contains(wide)), "{kernel}");
    }
    assert_eq!(calls(&assembly, module), []);
}

#[test]
fn a_call_to_a_helper_or_an_intrinsic_is_found() {
    let kernel = |line: &str| {
        format!(
            "_RNvNtCs1_7kernels4avx23dot:\n\t.cfi_startproc\n.LBB0_1:\n\t{line}\n\tretq\n\
             _RNvNtCs1_7kernels6scalar3dot:\n\tcallq\tfmaf@PLT\n"
        )
    };
    for line in [
        "callq\t*_RNvNtCs1_7kernels4avx24load@GOTPCREL(%rip)",
        "jmp\t_RNvNtCs1_7kernels4avx24expf",
        "callq\t_RNvNtNtCs2_4core9core_arch3avx13__mm256_add_ps",
        "callq\tfmaf@PLT",
    ] {
        assert_eq!(calls(&kernel(line), "avx2").len(), 1, "{line}");
    }
    for line in [
        "vfmadd213ps\t%ymm1, %ymm2, %ymm3",
        "jne\t.LBB0_1",
        "callq\t*_RNvNtCs2_4core9panicking9panic_fmt@GOTPCREL(%rip)",
    ] {
        assert_eq!(calls(&kernel(line), "avx2"), [], "{line}");
    }
}

/// On arm64 every function may use NEON, so there the assembly would not show
/// a missing attribute.
#[test]
fn every_function_has_the_features_of_its_file() {
    for (source, features) in [
        (include_str!("../src/neon.rs"), "neon"),
        (include_str!("../src/avx2.rs"), "avx2,fma,f16c"),
    ] {
        let want = format!("#[target_feature(enable = \"{features}\")]");
        let mut functions = 0;
        for (before, line) in source.lines().zip(source.lines().skip(1)) {
            if line.starts_with("fn ") || line.starts_with("pub") && line.contains(" fn ") {
                assert_eq!(before, want, "{line}");
                functions += 1;
            }
        }
        assert_eq!(source.matches(&want).count(), functions);
        assert!(functions > 10);
    }
}
