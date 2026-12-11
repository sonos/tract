use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use tract_core::internal::*;
use tract_gpu::memory::{DeviceMemSchema, DeviceMemoryPool, SchemaOptions};
use tract_gpu::turn_handler::schema_hints;

use crate::context::TRACT_WGPU_FRAME_BUDGET_MB;
use crate::context::with_wgpu_queue;

/// Plans a model's device memory as tract-gpu's arena does, but gives each partition a buffer of
/// its own: a dispatch cannot bind two regions of one buffer as a read and a write. A node's
/// inputs are alive while it runs, so they never share a partition with its outputs. The buffers
/// stay with the thread for the plan's next turn, and the bind groups built on them with it.
/// A model whose shapes cannot be planned gets no partitions.
///
/// It also hands the queue the frame budget the plan was prepared with
/// (`TRACT_WGPU_FRAME_BUDGET_MB`), for the length of each turn.
#[derive(Debug)]
pub struct WgpuTurnHandler {
    schema: Option<DeviceMemSchema>,
    /// Names the plan's buffers in the queue, which lets them go once the plan is dropped.
    token: Arc<u64>,
    frame_budget: u64,
}

impl WgpuTurnHandler {
    pub fn for_plan(plan: &TypedSimplePlan, hints: Option<&SymbolValues>) -> TractResult<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let options = SchemaOptions {
            plan_host_synced: false,
            exclude_outputs: true,
            min_shared_size: 1 << 16,
        };
        let schema = schema_hints(plan, hints)
            .map(|hints| {
                DeviceMemSchema::build_with(
                    plan.model(),
                    plan.order_without_consts(),
                    &hints,
                    options,
                )
                .context("While planning device memory. Missing hint ?")
            })
            .transpose()?;
        Ok(Self {
            schema,
            token: Arc::new(NEXT.fetch_add(1, Ordering::Relaxed)),
            frame_budget: TRACT_WGPU_FRAME_BUDGET_MB.get() as u64 * (1 << 20),
        })
    }
}

impl TurnStateHandler for WgpuTurnHandler {
    fn before_plan_eval(&self, turn: &mut TurnState) -> TractResult<()> {
        with_wgpu_queue(|q| {
            q.set_plan_frame_budget(Some(self.frame_budget));
            Ok(())
        })?;
        if let Some(schema) = &self.schema {
            let resolved = schema.resolve_partitions(&turn.resolved_symbols)?;
            let buffers =
                with_wgpu_queue(|q| Ok(q.partition_buffers(&self.token, &resolved.sizes)))?;
            turn.shared.insert(DeviceMemoryPool::from_partitions(resolved, buffers)?);
        }
        Ok(())
    }

    fn after_plan_eval(&self, turn: &mut TurnState) -> TractResult<()> {
        turn.shared.remove::<DeviceMemoryPool>();
        with_wgpu_queue(|q| {
            q.set_plan_frame_budget(None);
            Ok(())
        })
    }
}
