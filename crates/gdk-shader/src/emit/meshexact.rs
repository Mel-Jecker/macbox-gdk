//! Exact dynamic mesh output counts (`Options::mesh_exact`, `MACBOX_MESH_EXACT`).
//!
//! A console mesh program sends its per-group vertex and primitive counts from
//! thread 0 in an allocation request (`s_sendmsg` 9, `m0 = vertices | primitives << 12`)
//! inside a thread-0-only branch. DXIL requires a single `setMeshOutputCounts`
//! dominating every output export with identical counts across all lanes.
//! When the counts are computed in the immediate dominator `D` of the request
//! block (reached by every lane, outside any loop, and dominating every export),
//! `setMeshOutputCounts` can be emitted at `D`'s exit with the clamped runtime
//! counts instead of reserving the declared maxima on Apple Silicon TBDR.

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{Exit, M0, Program, Reg, Value};

/// Recovered runtime vertex/primitive count values and their dominating block.
#[derive(Debug, Clone, Copy)]
pub(super) struct Plan {
    /// IR block D: immediate dominator of the `s_sendmsg` request block.
    pub block: usize,
    pub vertices: Value,
    pub primitives: Value,
}

const SHAPE: &str = "m0 shape";

/// Analyzes mesh program `p` whose exports lie in `export_blocks` and returns
/// the exact count plan, or a short reason why the maxima fallback is needed.
pub(super) fn plan(
    p: &Program,
    export_blocks: &HashSet<usize>,
    alloc_req: u16,
) -> Result<Plan, &'static str> {
    let requests: Vec<(usize, usize)> = p
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, blk)| blk.insts.iter().enumerate().map(move |(i, inst)| (b, i, inst)))
        .filter(|(_, _, inst)| {
            inst.name() == "s_sendmsg"
                && matches!(inst.fields, Fields::Sopp { imm } if imm & 0xF == alloc_req)
        })
        .map(|(b, i, _)| (b, i))
        .collect();
    let &[(a, ri)] = &requests[..] else {
        return Err("requests");
    };
    let mut def: HashMap<Value, (usize, usize)> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        for (i, inst) in blk.insts.iter().enumerate() {
            for &(_, w) in &inst.writes {
                def.insert(w, (b, i));
            }
        }
    }
    let inst_at = |(b, i): (usize, usize)| &p.blocks[b].insts[i];
    let scalar_src = |inst: &crate::ir::Inst, k: usize| -> Option<Value> {
        let Fields::Sop { src, .. } = &inst.fields else {
            return None;
        };
        match src.get(k)? {
            &Operand::Scalar { code, dwords: 1 } => inst.read(Reg::S(code)),
            _ => None,
        }
    };
    // Follow plain scalar copies (`s_mov_b32`).
    let moves = |mut v: Value| -> Value {
        for _ in 0..64 {
            match def.get(&v).map(|&s| inst_at(s)) {
                Some(inst) if inst.name() == "s_mov_b32" => match scalar_src(inst, 0) {
                    Some(w) => v = w,
                    None => break,
                },
                _ => break,
            }
        }
        v
    };
    let m0 = inst_at((a, ri)).read(Reg::S(M0)).ok_or(SHAPE)?;
    let or = def.get(&moves(m0)).map(|&s| inst_at(s)).ok_or(SHAPE)?;
    if or.name() != "s_or_b32" {
        return Err(SHAPE);
    }
    let sides = [
        scalar_src(or, 0).ok_or(SHAPE)?,
        scalar_src(or, 1).ok_or(SHAPE)?,
    ]
    .map(moves);
    let shifted = |v: Value| -> Option<Value> {
        let inst = def.get(&v).map(|&s| inst_at(s))?;
        let Fields::Sop { src, .. } = &inst.fields else {
            return None;
        };
        let by_12 = matches!(
            src.get(1),
            Some(Operand::Const(140)) | Some(Operand::Literal(12))
        );
        (inst.name() == "s_lshl_b32" && by_12)
            .then(|| scalar_src(inst, 0))
            .flatten()
            .map(moves)
    };
    let (vertices, primitives) = match (shifted(sides[0]), shifted(sides[1])) {
        (None, Some(pr)) => (sides[0], pr),
        (Some(pr), None) => (sides[1], pr),
        _ => return Err(SHAPE),
    };
    // Both count values must be defined outside the thread-0 request block `a`.
    let phis_a: HashSet<Value> = p.blocks[a].phis.iter().map(|phi| phi.value).collect();
    for v in [vertices, primitives] {
        if def.get(&v).is_some_and(|d| d.0 == a) || phis_a.contains(&v) {
            return Err(SHAPE);
        }
    }
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        index[b] = n;
    }
    let idom = crate::ir::idoms(&p.blocks, &order, &index);
    let d = idom[a];
    if d == usize::MAX || d == a {
        return Err("request in the entry");
    }
    // Every export must be strictly dominated by D (not in D and not reachable without D).
    let without_d = reached(p, 0, d);
    if export_blocks.contains(&d) || export_blocks.iter().any(|&e| without_d[e]) {
        return Err("export not behind");
    }
    // No lane may exit before reaching D.
    let ends = |b: usize| matches!(p.blocks[b].exit, Exit::End | Exit::Indirect);
    if d != 0 && (0..p.blocks.len()).any(|b| without_d[b] && ends(b)) {
        return Err("not every lane");
    }
    // D must not lie inside a loop.
    let mut again = vec![false; p.blocks.len()];
    let mut stack: Vec<usize> = p.blocks[d].exit.successors().to_vec();
    while let Some(b) = stack.pop() {
        if b == d {
            return Err("in a loop");
        }
        if !std::mem::replace(&mut again[b], true) {
            stack.extend(p.blocks[b].exit.successors());
        }
    }
    Ok(Plan {
        block: d,
        vertices,
        primitives,
    })
}

/// Blocks reachable from `from` without entering `avoid`.
fn reached(p: &Program, from: usize, avoid: usize) -> Vec<bool> {
    let mut seen = vec![false; p.blocks.len()];
    if from == avoid {
        return seen;
    }
    let mut stack = vec![from];
    seen[from] = true;
    while let Some(b) = stack.pop() {
        for s in p.blocks[b].exit.successors() {
            if s != avoid && !seen[s] {
                seen[s] = true;
                stack.push(s);
            }
        }
    }
    seen
}
