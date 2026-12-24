//! Loader for a released universal shellff table (`shellff-parameters`, format_version 2).
//!
//! Mirrors the harness path `shellff_params.load_release` -> `shellff_params.param_table` ->
//! PyO3 `shellff_typed_table` (multi-step-reactions-harness, `services/microsolv/microsolv/
//! shellff_params.py` and `crates/microsolv-core/src/lib.rs`): start from the typed provisional
//! table, replace every atom-type row `[z_val, slater_a, eta_extra, alpha, rep_k, c6, sqrt_q,
//! ct_c, chi]`, set `bond_sigma` / `ct_gap` on the table and `a_thole` / `s6` / `s8` on the
//! options, and fill the four type-tuple sections. All values are atomic units.

use serde_json::{Map, Value};

use crate::shellff::gnn::{MpnnLayer, NeuralParamModel};
use crate::shellff::typing::{
    is_supported_typing_version, is_v3_physics, type_index, TYPING_VERSION,
};
use crate::shellff::{
    AngleTypeParams, BondTypeParams, ImproperTypeParams, ShellOptions, SolidOverlaySpec,
    TorsionTypeParams, TypeParams, TypedTable,
};

/// Field order of an atom-type row (`shellff_params.TYPED_FIELDS` / `TYPED_FIELDS_V3`).
pub const TYPED_FIELDS: [&str; 9] = [
    "z_val", "slater_a", "eta_extra", "alpha", "rep_k", "c6", "sqrt_q", "ct_c", "chi",
];
pub const TYPED_FIELDS_V3: [&str; 13] = [
    "z_val", "slater_a", "eta_extra", "alpha", "rep_k", "c6", "sqrt_q", "ct_c", "chi",
    "mu_par", "q_zz", "sigma_c", "q_oo",
];
const GLOBAL_FIELDS: [&str; 5] = ["bond_sigma", "ct_gap", "a_thole", "s6", "s8"];
const GLOBAL_FIELDS_V3: [&str; 8] = [
    "bond_sigma",
    "ct_gap",
    "a_thole",
    "s6",
    "s8",
    "intra_hb_amp",
    "hb_soft_k2",
    "hb_ion_amp",
];

/// A parsed released table: the typed table plus the global options it carries.
#[derive(Clone, Debug)]
pub struct LoadedTable {
    pub table: TypedTable,
    pub a_thole: f64,
    pub s6: f64,
    pub s8: f64,
    pub table_version: String,
    pub status: String,
    pub solid_overlay: Option<SolidOverlaySpec>,
}

impl LoadedTable {
    /// Return a copy of this table with a [`SolidOverlaySpec`] attached (base parameters frozen).
    pub fn with_solid_overlay(&self, overlay: SolidOverlaySpec) -> Self {
        let mut out = self.clone();
        out.solid_overlay = Some(overlay);
        out
    }

    /// Default evaluation options with this table's globals.
    pub fn options(&self) -> ShellOptions {
        ShellOptions {
            a_thole: self.a_thole,
            s6: self.s6,
            s8: self.s8,
            ..ShellOptions::default()
        }
    }
}

fn num(v: &Value, where_: &str) -> Result<f64, String> {
    v.as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("{where_} must be a finite number"))
}

fn obj<'a>(v: &'a Value, where_: &str) -> Result<&'a Map<String, Value>, String> {
    v.as_object()
        .ok_or_else(|| format!("{where_} must be an object"))
}

fn f64_vec(v: &Value, where_: &str) -> Result<Vec<f64>, String> {
    let arr = v
        .as_array()
        .ok_or_else(|| format!("{where_} must be an array"))?;
    arr.iter().map(|x| num(x, where_)).collect()
}

fn parse_neural_param(v: &Value) -> Result<NeuralParamModel, String> {
    let m = obj(v, "neural_param")?;
    let get = |k: &str| -> Result<&Value, String> {
        m.get(k)
            .ok_or_else(|| format!("neural_param lacks key {k:?}"))
    };
    let version = get("version")?
        .as_u64()
        .ok_or("neural_param.version must be an integer")? as u32;
    let hidden_dim = get("hidden_dim")?
        .as_u64()
        .ok_or("neural_param.hidden_dim must be an integer")? as usize;
    let raw_layers = get("layers")?
        .as_array()
        .ok_or("neural_param.layers must be an array")?;
    let mut layers = Vec::with_capacity(raw_layers.len());
    for (idx, lv) in raw_layers.iter().enumerate() {
        let lm = obj(lv, &format!("neural_param.layers[{idx}]"))?;
        let lg = |k: &str| -> Result<Vec<f64>, String> {
            let x = lm
                .get(k)
                .ok_or_else(|| format!("neural_param.layers[{idx}] lacks {k:?}"))?;
            f64_vec(x, &format!("neural_param.layers[{idx}].{k}"))
        };
        layers.push(MpnnLayer {
            w_m1: lg("w_m1")?,
            w_m2: lg("w_m2")?,
            w_me: lg("w_me")?,
            b_m: lg("b_m")?,
            w_u1: lg("w_u1")?,
            w_u2: lg("w_u2")?,
            b_u: lg("b_u")?,
            ln_g: lg("ln_g")?,
            ln_b: lg("ln_b")?,
        });
    }
    let fv = |k: &str| f64_vec(get(k)?, &format!("neural_param.{k}"));
    let model = NeuralParamModel {
        version,
        hidden_dim,
        w_in: fv("w_in")?,
        b_in: fv("b_in")?,
        type_emb: fv("type_emb")?,
        layers,
        w_a1: fv("w_a1")?,
        b_a1: fv("b_a1")?,
        w_a2: fv("w_a2")?,
        b_a2: fv("b_a2")?,
        w_bs: fv("w_bs")?,
        w_be: fv("w_be")?,
        b_bs: fv("b_bs")?,
        w_bk: fv("w_bk")?,
        b_bk: num(get("b_bk")?, "neural_param.b_bk")?,
        w_bsig: fv("w_bsig")?,
        b_bsig: num(get("b_bsig")?, "neural_param.b_bsig")?,
        w_bflux: fv("w_bflux")?,
        w_tc: fv("w_tc")?,
        w_te: fv("w_te")?,
        w_tp: fv("w_tp")?,
        w_tb: fv("w_tb")?,
        b_t: fv("b_t")?,
        w_t2: fv("w_t2")?,
        b_t2: fv("b_t2")?,
    };
    model.validate().map_err(|e| e.to_string())?;
    Ok(model)
}

/// Parse the JSON text of a released table (or the `param_table` dict form of the harness).
pub fn typed_table_from_json(text: &str) -> Result<LoadedTable, String> {
    let root: Value = serde_json::from_str(text).map_err(|e| format!("invalid JSON: {e}"))?;
    let root = obj(&root, "table")?;
    let version = root
        .get("typing_version")
        .and_then(Value::as_str)
        .ok_or("table has no typing_version (not a universal typed table)")?;
    if !is_supported_typing_version(version) {
        return Err(format!(
            "table was made for typing scheme {version:?}, this code implements \
             {TYPING_VERSION:?}"
        ));
    }
    if let Some(fv) = root.get("format_version") {
        if fv.as_i64() != Some(2) {
            return Err(format!("unsupported format_version {fv}"));
        }
    }
    let v3 = is_v3_physics(version);
    let mut out = if v3 {
        TypedTable::provisional_v3()
    } else {
        TypedTable::provisional()
    };
    out.typing_version = version.to_string();
    let mut opts = ShellOptions::default();

    // atom types: dict rows (parameter file) or 9/12-value lists (param_table form)
    let types = obj(
        root.get("atom_types").ok_or("table has no atom_types")?,
        "atom_types",
    )?;
    for (name, row) in types {
        if type_index(name).is_none() {
            return Err(format!("unknown atom type {name:?}"));
        }
        let vals: Vec<f64> = match row {
            Value::Object(m) => {
                if v3 {
                    for k in m.keys() {
                        if !TYPED_FIELDS_V3.contains(&k.as_str()) {
                            return Err(format!(
                                "atom_types[{name:?}] has unknown key {k:?}"
                            ));
                        }
                    }
                    let mut v = Vec::with_capacity(13);
                    for k in TYPED_FIELDS {
                        let x = m
                            .get(k)
                            .ok_or_else(|| format!("atom_types[{name:?}] lacks {k:?}"))?;
                        v.push(num(x, &format!("atom_types[{name:?}].{k}"))?);
                    }
                    for k in &TYPED_FIELDS_V3[9..] {
                        let val = match m.get(*k) {
                            Some(x) => num(x, &format!("atom_types[{name:?}].{k}"))?,
                            None => 0.0,
                        };
                        v.push(val);
                    }
                    v
                } else {
                    if m.len() != TYPED_FIELDS.len() {
                        return Err(format!(
                            "atom_types[{name:?}] must have exactly the keys {TYPED_FIELDS:?}"
                        ));
                    }
                    TYPED_FIELDS
                        .iter()
                        .map(|k| {
                            m.get(*k)
                                .ok_or_else(|| format!("atom_types[{name:?}] lacks {k:?}"))
                                .and_then(|v| num(v, &format!("atom_types[{name:?}].{k}")))
                        })
                        .collect::<Result<_, _>>()?
                }
            }
            Value::Array(a) if a.len() == 9 || (v3 && (a.len() == 12 || a.len() == 13)) => a
                .iter()
                .map(|v| num(v, &format!("atom_types[{name:?}]")))
                .collect::<Result<_, _>>()?,
            _ => {
                return Err(format!(
                    "atom_types[{name:?}]: expected {} values",
                    if v3 { "9, 12 or 13" } else { "9" }
                ))
            }
        };
        let tp = if vals.len() == 13 {
            TypeParams::from_row_v3_full([
                vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7], vals[9],
                vals[10], vals[11], vals[12],
            ])
        } else if vals.len() == 12 {
            TypeParams::from_row_v3([
                vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7], vals[9],
                vals[10], vals[11],
            ])
        } else {
            let mut head = [0.0; 8];
            head.copy_from_slice(&vals[..8]);
            TypeParams::from_row(head)
        };
        out.set_type(name, tp, vals[8]).map_err(|e| e.to_string())?;
    }

    // globals: nested "globals" object (parameter file) or top-level keys (param_table form)
    let allowed_globs: &[&str] = if v3 { &GLOBAL_FIELDS_V3 } else { &GLOBAL_FIELDS };
    let globals = match root.get("globals") {
        Some(g) => obj(g, "globals")?.clone(),
        None => root
            .iter()
            .filter(|(k, _)| allowed_globs.contains(&k.as_str()))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
    };
    for (key, value) in &globals {
        let v = num(value, &format!("globals.{key}"))?;
        match key.as_str() {
            "bond_sigma" => out.bond_sigma = v,
            "ct_gap" => out.ct_gap = v,
            "a_thole" => opts.a_thole = v,
            "s6" => opts.s6 = v,
            "s8" => opts.s8 = v,
            "intra_hb_amp" if v3 => out.intra_hb_amp = Some(v),
            "hb_soft_k2" if v3 => out.hb_soft_k2 = Some(v),
            "hb_ion_amp" if v3 => out.hb_ion_amp = Some(v),
            other => return Err(format!("unknown globals key {other:?}")),
        }
    }
    if let Some(np) = root.get("neural_param") {
        if !np.is_null() {
            out.neural_param = Some(parse_neural_param(np)?);
        }
    }

    type SectionRows = Vec<(String, Vec<(String, f64)>)>;
    let section = |key: &str| -> Result<SectionRows, String> {
        let Some(v) = root.get(key) else {
            return Ok(Vec::new());
        };
        let mut rows = Vec::new();
        for (name, entry) in obj(v, key)? {
            let mut items = Vec::new();
            for (field, x) in obj(entry, &format!("{key}[{name:?}]"))? {
                items.push((field.clone(), num(x, &format!("{key}[{name:?}].{field}"))?));
            }
            rows.push((name.clone(), items));
        }
        Ok(rows)
    };
    let unknown = |key: &str, name: &str, field: &str| {
        format!("{key}[{name:?}]: unknown field {field:?}")
    };
    for (name, items) in section("bond_types")? {
        let mut b = BondTypeParams::default();
        for (field, v) in items {
            match field.as_str() {
                "k_scale" => b.k_scale = v,
                "sigma_scale" => b.sigma_scale = v,
                "de_scale" => b.de_scale = v,
                "flux" => b.flux = v,
                other => return Err(unknown("bond_types", &name, other)),
            }
        }
        out.bond_types.insert(name, b);
    }
    for (name, items) in section("angle_types")? {
        let mut a = AngleTypeParams::default();
        for (field, v) in items {
            match field.as_str() {
                "k_scale" => a.k_scale = v,
                "ub_k" => a.ub_k = v,
                "sb_k" => a.sb_k = v,
                "flux" => a.flux = v,
                "bb_flux" => a.bb_flux = v,
                other => return Err(unknown("angle_types", &name, other)),
            }
        }
        out.angle_types.insert(name, a);
    }
    for (name, items) in section("improper_types")? {
        let mut imp = ImproperTypeParams::default();
        for (field, v) in items {
            match field.as_str() {
                "k_scale" => imp.k_scale = v,
                "wag_k" => imp.wag_k = v,
                other => return Err(unknown("improper_types", &name, other)),
            }
        }
        out.improper_types.insert(name, imp);
    }
    for (name, items) in section("torsion_types")? {
        let mut t = TorsionTypeParams::default();
        for (field, v) in items {
            match field.as_str() {
                "scale" => t.scale = v,
                "v1" => t.v[0] = v,
                "v2" => t.v[1] = v,
                "v3" => t.v[2] = v,
                "v4" => t.v4 = v,
                "v6" => t.v6 = v,
                other => return Err(unknown("torsion_types", &name, other)),
            }
        }
        out.torsion_types.insert(name, t);
    }
    if let Some(m) = root.get("molecules").and_then(Value::as_object) {
        if !m.is_empty() {
            return Err("tables with a molecule library are not supported".into());
        }
    }
    if !(opts.a_thole > 0.0 && opts.s6 >= 0.0 && opts.s8 >= 0.0) {
        return Err("a_thole must be > 0 and s6, s8 must be >= 0".into());
    }
    if out.ct_gap < opts.min_ct_gap * (1.0 - 1e-12) {
        return Err("ct_gap is below the 12 eV floor of the charge-transfer bias".into());
    }
    out.validate().map_err(|e| e.to_string())?;
    let solid_overlay = match root.get("solid_overlay") {
        None | Some(Value::Null) => None,
        Some(v) => Some(SolidOverlaySpec::from_json(&v.to_string())?),
    };
    Ok(LoadedTable {
        table: out,
        a_thole: opts.a_thole,
        s6: opts.s6,
        s8: opts.s8,
        table_version: root
            .get("table_version")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string(),
        status: root
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string(),
        solid_overlay,
    })
}

/// The table shipped with this crate (`data/shellff_tables/2026.12.10.json`).
pub const DEFAULT_TABLE_JSON: &str = include_str!("../data/shellff_tables/2026.12.10.json");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_table_parses() {
        let t = typed_table_from_json(DEFAULT_TABLE_JSON).unwrap();
        assert_eq!(t.table_version, "2026.12.10");
        assert!(t.a_thole > 0.0);
        assert!(!t.table.bond_types.is_empty());
        assert!(!t.table.torsion_types.is_empty());
        assert!(t.table.neural_param.is_some());
    }

    #[test]
    fn legacy_2026_12_5_table_still_parses() {
        let raw = include_str!("../data/shellff_tables/2026.12.5.json");
        let t = typed_table_from_json(raw).unwrap();
        assert_eq!(t.table_version, "2026.12.5");
        assert!(t.table.neural_param.is_none());
    }

    #[test]
    fn wrong_typing_version_is_refused() {
        let bad = DEFAULT_TABLE_JSON.replace("shellff-typing-4", "shellff-typing-0");
        assert!(typed_table_from_json(&bad).is_err());
    }
}
