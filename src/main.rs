use ndarray::{Array, Dim};
use ort::{
    execution_providers::CPUExecutionProvider,
    inputs,
    session::{builder::GraphOptimizationLevel, Session},
    value::TensorRef,
};
use std::time::Instant;

// ── Batch sizes to test ───────────────────────────────────────────────────────

const BATCH_SIZES: &[usize] = &[1, 8, 32, 100, 500, 1000];

// ── Model paths (relative to working directory) ──────────────────────────────

const MODEL_ACAI_H: &str = "data/models/acai_h.d1_dnn_20201130.onnx";
const MODEL_ACAI_N: &str = "data/models/acai_n.d1_dnn_20201130.onnx";
const MODEL_ACAI_V: &str = "data/models/acai_v.d1_dnn_20201130.onnx";
const MODEL_ACAI_O: &str = "data/models/acai_o.d1_dnn_20201130.onnx";
const MODEL_ACAI_B: &str = "data/models/acai_b.d1_dnn_20201130.onnx";
const MODEL_BTSBOT: &str = "data/models/btsbot-v1.0.1.onnx";

// ── GPU status ────────────────────────────────────────────────────────────────

fn print_gpu_status() {
    #[cfg(feature = "gpu")]
    {
        use ort::execution_providers::{CUDAExecutionProvider, ExecutionProvider};
        match CUDAExecutionProvider::default().is_available() {
            Ok(true) => println!("GPU : ENABLED  — CUDA execution provider is available"),
            Ok(false) => println!("GPU : DISABLED — compiled with gpu feature but CUDA EP not available at runtime (no GPU / driver issue)"),
            Err(e) => println!("GPU : DISABLED — could not query CUDA EP: {e}"),
        }
    }
    #[cfg(not(feature = "gpu"))]
    {
        println!("GPU : DISABLED — binary was not compiled with --features gpu");
    }
}

// ── Session builder ───────────────────────────────────────────────────────────

fn load_session(path: &str, use_gpu: bool) -> ort::Result<Session> {
    let mut builder = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(1)?;

    if use_gpu {
        #[cfg(feature = "gpu")]
        {
            builder = builder.with_execution_providers([
                ort::execution_providers::CUDAExecutionProvider::default().build(),
                CPUExecutionProvider::default().build(),
            ])?;
        }
        #[cfg(not(feature = "gpu"))]
        {
            builder = builder
                .with_execution_providers([CPUExecutionProvider::default().build()])?;
        }
    } else {
        builder = builder
            .with_execution_providers([CPUExecutionProvider::default().build()])?;
    }

    builder.commit_from_file(path)
}

// ── Dummy input generators ────────────────────────────────────────────────────

/// ACAI: features (batch, 25) + triplets (batch, 63, 63, 3)
fn dummy_acai_inputs(
    batch: usize,
) -> (Array<f32, Dim<[usize; 2]>>, Array<f32, Dim<[usize; 4]>>) {
    let features = Array::from_elem((batch, 25), 0.5_f32);
    let triplets = Array::from_elem((batch, 63, 63, 3), 0.1_f32);
    (features, triplets)
}

/// BtsBot: metadata (batch, 25) + triplet (batch, 63, 63, 3)
fn dummy_btsbot_inputs(
    batch: usize,
) -> (Array<f32, Dim<[usize; 2]>>, Array<f32, Dim<[usize; 4]>>) {
    let metadata = Array::from_elem((batch, 25), 0.5_f32);
    let triplet = Array::from_elem((batch, 63, 63, 3), 0.1_f32);
    (metadata, triplet)
}

// ── Inference helpers ─────────────────────────────────────────────────────────

fn run_acai(
    session: &mut Session,
    features: &Array<f32, Dim<[usize; 2]>>,
    triplets: &Array<f32, Dim<[usize; 4]>>,
) -> ort::Result<Vec<f32>> {
    let model_inputs = inputs! {
        "features" => TensorRef::from_array_view(features)?,
        "triplets" => TensorRef::from_array_view(triplets)?,
    };
    let outputs = session.run(model_inputs)?;
    let (_, scores) = outputs["score"].try_extract_tensor::<f32>()?;
    Ok(scores.to_vec())
}

fn run_btsbot(
    session: &mut Session,
    metadata: &Array<f32, Dim<[usize; 2]>>,
    triplet: &Array<f32, Dim<[usize; 4]>>,
) -> ort::Result<Vec<f32>> {
    let model_inputs = inputs! {
        "triplet"  => TensorRef::from_array_view(triplet)?,
        "metadata" => TensorRef::from_array_view(metadata)?,
    };
    let outputs = session.run(model_inputs)?;
    let (_, scores) = outputs["fc_out"].try_extract_tensor::<f32>()?;
    Ok(scores.to_vec())
}

// ── Batch sweep ───────────────────────────────────────────────────────────────

fn run_sweep(use_gpu: bool) {
    let label = if use_gpu { "GPU" } else { "CPU" };
    println!("\n{}", "═".repeat(52));
    println!("  {label} sweep");
    println!("{}", "═".repeat(52));

    // Load all sessions once, reuse across batch sizes
    let t0 = Instant::now();
    let sessions = (|| -> ort::Result<_> {
        Ok((
            load_session(MODEL_ACAI_H, use_gpu)?,
            load_session(MODEL_ACAI_N, use_gpu)?,
            load_session(MODEL_ACAI_V, use_gpu)?,
            load_session(MODEL_ACAI_O, use_gpu)?,
            load_session(MODEL_ACAI_B, use_gpu)?,
            load_session(MODEL_BTSBOT, use_gpu)?,
        ))
    })();
    let (mut acai_h, mut acai_n, mut acai_v, mut acai_o, mut acai_b, mut btsbot) = match sessions {
        Ok(s) => s,
        Err(e) => { eprintln!("  Session load failed: {e}"); return; }
    };
    println!("  Session load : {:.1?}", t0.elapsed());

    println!("\n  {:>6}  {:>12}", "batch", "inference");
    println!("  {}", "-".repeat(22));

    for &batch_size in BATCH_SIZES {
        let (acai_features, acai_triplets) = dummy_acai_inputs(batch_size);
        let (btsbot_meta, btsbot_triplet) = dummy_btsbot_inputs(batch_size);

        let t1 = Instant::now();
        let result = (|| -> ort::Result<()> {
            run_acai(&mut acai_h, &acai_features, &acai_triplets)?;
            run_acai(&mut acai_n, &acai_features, &acai_triplets)?;
            run_acai(&mut acai_v, &acai_features, &acai_triplets)?;
            run_acai(&mut acai_o, &acai_features, &acai_triplets)?;
            run_acai(&mut acai_b, &acai_features, &acai_triplets)?;
            run_btsbot(&mut btsbot, &btsbot_meta, &btsbot_triplet)?;
            Ok(())
        })();
        let elapsed = t1.elapsed();

        match result {
            Ok(()) => println!("  {:>6}  {:>12.1?}", batch_size, elapsed),
            Err(e) => {
                let msg = e.to_string();
                let reason = if msg.contains("Failed to allocate") || msg.contains("out of memory") {
                    "OOM — batch too large for available GPU memory"
                } else {
                    "inference error (see below)"
                };
                println!("  {:>6}  {:>12.1?}  {reason}", batch_size, elapsed);
                if !msg.contains("Failed to allocate") && !msg.contains("out of memory") {
                    println!("    {msg}");
                }
            }
        }
    }

}

// ── Main ──────────────────────────────────────────────────────────────────────

fn main() {
    println!("onnx_docker_compatibility");
    print_gpu_status();

    run_sweep(false);
    run_sweep(true);
}
