fn main() {
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let out = format!("{}/hyperball.ptx", std::env::var("OUT_DIR").unwrap());
    let status = std::process::Command::new("nvcc")
        .args(["-ptx", "-O3", "-arch=sm_86", "src/kernels/hyperball.cu", "-o", &out])
        .status()
        .expect("nvcc not found: install the CUDA toolkit, or build with --no-default-features");
    assert!(status.success(), "nvcc could not compile the kernels");
    println!("cargo:rerun-if-changed=src/kernels/hyperball.cu");
}
