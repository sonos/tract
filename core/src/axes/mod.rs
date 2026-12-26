use crate::internal::*;

mod mapping;
mod model;

pub use mapping::AxesMapping;
pub use model::{for_model, full_axis_tracking};

/// Turns a possibly negative axis, counted from the end as in ONNX, into an
/// index in `0..rank`. Errors when `axis` lies outside `-rank..rank`. Use it
/// where an axis read from a model file enters tract.
pub fn resolve_axis(axis: i64, rank: usize) -> TractResult<usize> {
    let rank_i64 = rank as i64;
    ensure!((-rank_i64..rank_i64).contains(&axis), "Axis {axis} is out of range for rank {rank}");
    Ok(if axis < 0 { axis + rank_i64 } else { axis } as usize)
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Hash)]
pub struct Axis {
    pub inputs: TVec<TVec<usize>>,
    pub outputs: TVec<TVec<usize>>,
    pub repr: char,
}

impl Axis {
    pub fn new(repr: char, inputs: usize, outputs: usize) -> Axis {
        Axis { repr, inputs: tvec!(tvec!(); inputs), outputs: tvec!(tvec!(); outputs) }
    }

    pub fn natural(inputs: usize, outputs: usize, repr: char, axis_id: usize) -> Axis {
        let inputs = tvec!(tvec!(axis_id); inputs);
        let outputs = tvec!(tvec!(axis_id); outputs);
        Axis { inputs, outputs, repr }
    }

    #[allow(dead_code)]
    pub fn input(mut self, input_id: usize, axis: usize) -> Axis {
        self.add_input(input_id, axis);
        self
    }

    pub fn output(mut self, output_id: usize, axis: usize) -> Axis {
        self.add_output(output_id, axis);
        self
    }

    pub fn inputs_count(mut self, inputs: usize) -> Axis {
        self.inputs.resize(inputs, tvec!());
        self
    }

    pub fn outputs_count(mut self, outputs: usize) -> Axis {
        self.outputs.resize(outputs, tvec!());
        self
    }

    pub fn ensure_inputs_count(&mut self, inputs: usize) {
        if self.inputs.len() < inputs {
            self.inputs.resize(inputs, tvec!())
        }
    }

    pub fn ensure_outputs_count(&mut self, outputs: usize) {
        if self.outputs.len() < outputs {
            self.outputs.resize(outputs, tvec!())
        }
    }

    pub fn add_input(&mut self, input_id: usize, axis: usize) {
        self.ensure_inputs_count(input_id + 1);
        self.inputs[input_id].push(axis);
    }

    pub fn add_output(&mut self, output_id: usize, axis: usize) {
        self.ensure_outputs_count(output_id + 1);
        self.outputs[output_id].push(axis);
    }

    pub fn interface(&self, io: InOut) -> &[usize] {
        match io {
            InOut::In(ix) => &self.inputs[ix],
            InOut::Out(ix) => &self.outputs[ix],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_axis_counts_negatives_from_the_end() {
        assert_eq!(resolve_axis(0, 3).unwrap(), 0);
        assert_eq!(resolve_axis(2, 3).unwrap(), 2);
        assert_eq!(resolve_axis(-1, 3).unwrap(), 2);
        assert_eq!(resolve_axis(-3, 3).unwrap(), 0);
    }

    #[test]
    fn resolve_axis_refuses_out_of_range() {
        assert!(resolve_axis(3, 3).is_err());
        assert!(resolve_axis(-4, 3).is_err());
        assert!(resolve_axis(0, 0).is_err());
        assert!(resolve_axis(i64::MIN, 3).is_err());
        assert!(resolve_axis(i64::MAX, 3).is_err());
    }
}
