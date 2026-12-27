use std::env;
use std::io;
use std::path::PathBuf;
use std::process::Command;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for source in [
        "cuda_device.cuh",
        "pbc_short_range.cu",
        "pbc_short_pair.cuh",
        "water_md.cuh",
        "water_forces.cuh",
        "water_neighbors.cuh",
        "water_mixed.cuh",
        "water_mesh.cuh",
        "water_solid.cuh",
        "water_organic.cuh",
        "pbc_ewald.cu",
        "pbc_ewald_types.cuh",
        "pbc_ewald_setup.cuh",
        "pbc_ewald_radial.cuh",
        "pbc_ewald_gradient.cuh",
        "pbc_pcg.cu",
        "pbc_pcg_kernels.cuh",
        "pbc_spme_kernels.cuh",
        "pbc_mesh.cuh",
        "pbc_verlet.cuh",
        "pbc_mesh_ops.cuh",
    ] {
        println!("cargo:rerun-if-changed=src/shellff/{source}");
    }
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=SHELLFF_CUDA_ARCH");
    if env::var_os("CARGO_FEATURE_CUDA_SKIP_MIRI").is_none() {
        return Ok(());
    }
    if env::var("CARGO_CFG_TARGET_OS")? != "linux" {
        return Err(io::Error::other("the ShellFF CUDA build requires Linux").into());
    }

    let toolkit =
        env::var_os("CUDA_HOME").map_or_else(|| PathBuf::from("/usr/local/cuda"), PathBuf::from);
    let arch = env::var("SHELLFF_CUDA_ARCH").unwrap_or_else(|_| "sm_75".into());
    let out = PathBuf::from(
        env::var_os("OUT_DIR").ok_or_else(|| io::Error::other("OUT_DIR is missing"))?,
    );
    let compiler = toolkit.join("bin/nvcc");
    let status = Command::new(&compiler)
        .args([
            "--lib",
            "-O3",
            "-std=c++17",
            "-Xcompiler=-fPIC",
            "-lineinfo",
            "-arch",
        ])
        .arg(arch)
        .args([
            "src/shellff/pbc_short_range.cu",
            "src/shellff/pbc_pcg.cu",
            "src/shellff/pbc_ewald.cu",
            "-o",
        ])
        .arg(out.join("libshellff_cuda.a"))
        .status()
        .map_err(|error| io::Error::other(format!("{}: {error}", compiler.display())))?;
    if !status.success() {
        return Err(io::Error::other(format!("nvcc exited with {status}")).into());
    }

    println!("cargo:rustc-link-search=native={}", out.display());
    println!(
        "cargo:rustc-link-search=native={}",
        toolkit.join("lib64").display()
    );
    println!("cargo:rustc-link-lib=static=shellff_cuda");
    println!("cargo:rustc-link-lib=static=cudart_static");
    println!("cargo:rustc-link-lib=dylib=cufft");
    println!(
        "cargo:rustc-link-arg=-Wl,-rpath,{}",
        toolkit.join("lib64").display()
    );
    println!("cargo:rustc-link-lib=dylib=stdc++");
    Ok(())
}
