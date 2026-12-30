pub mod gpu;

#[derive(Clone)]
pub struct HwReport {
    pub gpus: Vec<gpu::GpuInfo>,
}

impl HwReport {
    pub fn primary_gpu(&self) -> Option<&gpu::GpuInfo> {
        self.gpus.iter().find(|g| g.discrete).or_else(|| self.gpus.first())
    }

    pub fn compute_gpu(&self) -> Option<&gpu::GpuInfo> {
        self.primary_gpu().filter(|g| g.discrete || cfg!(target_os = "macos"))
    }
}

pub fn probe() -> Result<HwReport, String> {
    let gpus = gpu::probe()?;
    Ok(HwReport { gpus })
}
