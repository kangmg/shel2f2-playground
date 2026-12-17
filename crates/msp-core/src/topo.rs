//! Fragment detection and per-atom formal charges for inputs that carry only a total charge.
//!
//! Re-exports the valence-safe 21-element / 68-type `shellff::topo` rules (`detect_fragments`,
//! `assign_formal_charges`, `monatomic_ion_charge`), ensuring exact parity between `msp_core`
//! and `microsolv_core`.

pub use crate::shellff::topo::{assign_formal_charges, detect_fragments, monatomic_ion_charge};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn na_water_fragments_and_charges() {
        let z = [11, 8, 1, 1];
        let pos = [
            [0.0, 0.0, 0.0],
            [2.3, 0.0, 0.0],
            [2.9, 0.76, 0.0],
            [2.9, -0.76, 0.0],
        ];
        let f = detect_fragments(&z, &pos).unwrap();
        assert_eq!(f, vec![0, 1, 1, 1]);
        let q = assign_formal_charges(&z, &pos, &f, 1.0).unwrap();
        assert_eq!(q, vec![1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn hydroxide_charge_on_oxygen() {
        let z = [8, 1];
        let pos = [[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]];
        let f = detect_fragments(&z, &pos).unwrap();
        let q = assign_formal_charges(&z, &pos, &f, -1.0).unwrap();
        assert!((q.iter().sum::<f64>() + 1.0).abs() < 1e-12);
        assert_eq!(q[0], -1.0);
        assert_eq!(q[1], 0.0);
    }

    #[test]
    fn neutral_ammonium_acetate_salt_and_multi_ion_salt_keep_ionic_charges() {
        let z = [7, 1, 1, 1, 1, 6, 8, 8, 1];
        let pos = [
            [0.0, 0.0, 0.0],
            [0.6, 0.6, 0.6],
            [-0.6, -0.6, 0.6],
            [-0.6, 0.6, -0.6],
            [0.6, -0.6, -0.6],
            [5.0, 0.0, 0.0],
            [5.6, 1.05, 0.0],
            [5.6, -1.05, 0.0],
            [3.9, 0.0, 0.0],
        ];
        let f = detect_fragments(&z, &pos).unwrap();
        assert_eq!(f, vec![0, 0, 0, 0, 0, 1, 1, 1, 1]);
        let q = assign_formal_charges(&z, &pos, &f, 0.0).unwrap();
        assert_eq!(q, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5, -0.5, 0.0]);

        let z2 = [11, 11, 6, 8, 8, 1, 6, 8, 8, 1];
        let pos2 = [
            [-5.0, 0.0, 0.0],
            [15.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.6, 1.05, 0.0],
            [0.6, -1.05, 0.0],
            [-1.1, 0.0, 0.0],
            [8.0, 0.0, 0.0],
            [8.6, 1.05, 0.0],
            [8.6, -1.05, 0.0],
            [6.9, 0.0, 0.0],
        ];
        let f2 = detect_fragments(&z2, &pos2).unwrap();
        let q2 = assign_formal_charges(&z2, &pos2, &f2, 0.0).unwrap();
        assert_eq!(q2, vec![1.0, 1.0, 0.0, -0.5, -0.5, 0.0, 0.0, -0.5, -0.5, 0.0]);
    }

    #[test]
    fn zwitterion_and_nitro_and_nitrate_formal_charges_are_exact() {
        let z_gly = [7, 1, 1, 1, 6, 1, 1, 6, 8, 8];
        let pos_gly = [
            [0.0, 0.0, 0.0],
            [-0.5, 0.8, 0.4],
            [-0.5, -0.8, 0.4],
            [-0.5, 0.0, -0.9],
            [1.48, 0.0, 0.0],
            [1.85, 0.88, 0.5],
            [1.85, -0.88, 0.5],
            [2.05, 0.0, -1.42],
            [1.35, 0.0, -2.45],
            [3.30, 0.0, -1.45],
        ];
        let fg = detect_fragments(&z_gly, &pos_gly).unwrap();
        let qg = assign_formal_charges(&z_gly, &pos_gly, &fg, 0.0).unwrap();
        assert_eq!(qg, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5, -0.5]);

        let z_nm = [6, 1, 1, 1, 7, 8, 8];
        let pos_nm = [
            [0.0, 0.0, 0.0],
            [-0.5, 0.9, 0.3],
            [-0.5, -0.9, 0.3],
            [-0.5, 0.0, -1.0],
            [1.49, 0.0, 0.0],
            [2.05, 1.08, 0.0],
            [2.05, -1.08, 0.0],
        ];
        let fnm = detect_fragments(&z_nm, &pos_nm).unwrap();
        let qnm = assign_formal_charges(&z_nm, &pos_nm, &fnm, 0.0).unwrap();
        assert_eq!(qnm, vec![0.0, 0.0, 0.0, 0.0, 1.0, -0.5, -0.5]);

        let z_no3 = [7, 8, 8, 8];
        let pos_no3 = [
            [0.0, 0.0, 0.0],
            [1.25, 0.0, 0.0],
            [-0.625, 1.0825, 0.0],
            [-0.625, -1.0825, 0.0],
        ];
        let fno3 = detect_fragments(&z_no3, &pos_no3).unwrap();
        let qno3 = assign_formal_charges(&z_no3, &pos_no3, &fno3, -1.0).unwrap();
        assert!((qno3[0] - 1.0).abs() < 1e-12);
        for &qk in &qno3[1..4] {
            assert!((qk + 2.0 / 3.0).abs() < 1e-12);
        }
    }

    #[test]
    fn perchlorate_divalent_mg_and_nitrite_formal_charges_are_exact() {
        // Mg2+ + 2 ClO4- at total_charge = 0
        let d = 1.46 / 3.0_f64.sqrt();
        let z = [12, 17, 8, 8, 8, 8, 17, 8, 8, 8, 8];
        let pos = [
            [0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [5.0 + d, d, d],
            [5.0 + d, -d, -d],
            [5.0 - d, d, -d],
            [5.0 - d, -d, d],
            [-5.0, 0.0, 0.0],
            [-5.0 + d, d, d],
            [-5.0 + d, -d, -d],
            [-5.0 - d, d, -d],
            [-5.0 - d, -d, d],
        ];
        let f = detect_fragments(&z, &pos).unwrap();
        assert_eq!(f, vec![0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]);
        let q = assign_formal_charges(&z, &pos, &f, 0.0).unwrap();
        assert_eq!(
            q,
            vec![2.0, 0.0, -0.25, -0.25, -0.25, -0.25, 0.0, -0.25, -0.25, -0.25, -0.25]
        );

        // Nitrite NO2- (Q = -1)
        let z_no2 = [7, 8, 8];
        let pos_no2 = [[0.0, 0.0, 0.0], [1.05, 0.65, 0.0], [-1.05, 0.65, 0.0]];
        let f_no2 = detect_fragments(&z_no2, &pos_no2).unwrap();
        let q_no2 = assign_formal_charges(&z_no2, &pos_no2, &f_no2, -1.0).unwrap();
        assert_eq!(q_no2, vec![0.0, -0.5, -0.5]);
    }
}
