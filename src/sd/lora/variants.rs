//! Adapter variants tested against direct scalar formulas.
use super::*;
use crate::flux::tiny::Tensors as Writer;

fn patched(base_shape: &[usize], adapter: &Writer, strength: f32) -> Result<Vec<f32>> {
    let dir = crate::testdir::TestDir::new(&format!("sd-lycoris-{:?}", std::thread::current().id()));
    let path = dir.join("patch.safetensors");
    adapter.write(&path)?;
    let mut t = Writer::new(3);
    t.add("layer.weight", base_shape, 0., 0.25);
    let base = dir.join("base.safetensors");
    t.write(&base)?;
    let mut model = Tensors::open(&base)?;
    let set = Arc::new(Loras::open(&[LoraSpec::new(path, strength)])?);
    model.set_lora(set.resolve(Part::Unet, &model)?);
    let w = model.f32("layer.weight")?;
    set.report()?;
    Ok(w)
}

#[test]
fn tucker_locon_and_loha_include_each_spatial_tap() -> Result<()> {
    let core = (0..24).map(|i| (i % 9) as f32 - 4.).collect::<Vec<_>>();
    let down = [1., 2., -1., 0., 1., 2.];
    let up = [0., 1., -1., 2., 1., 1., 3., 1.];
    let up_t = (0..8).map(|i| up[i % 4 * 2 + i / 4]).collect::<Vec<_>>();
    let mut con = Writer::new(19);
    con.list
        .push(("lora_unet_layer.lora_down.weight".into(), vec![2, 3, 1, 1], down.to_vec()));
    con.list
        .push(("lora_unet_layer.lora_up.weight".into(), vec![4, 2, 1, 1], up.to_vec()));
    con.list
        .push(("lora_unet_layer.lora_mid.weight".into(), vec![2, 2, 2, 3], core.clone()));
    let mut hada = Writer::new(2);
    for i in [1, 2] {
        for (k, shape, data) in [
            (format!("w{i}_a"), vec![2, 4], up_t.clone()),
            (format!("w{i}_b"), vec![2, 3], down.to_vec()),
            (format!("t{i}"), vec![2, 2, 2, 3], core.clone()),
        ] {
            hada.list.push((format!("lycoris_layer.hada_{k}"), shape, data));
        }
    }
    hada.add("lycoris_layer.alpha", &[1], 0., 1.);
    let base = [4, 3, 2, 3];
    let a = patched(&base, &con, 0.5)?;
    let b = patched(&base, &hada, -0.5)?;
    for p in 0..4 {
        for q in 0..3 {
            for k in 0..6 {
                let mut sum = 0.;
                for i in 0..2 {
                    for j in 0..2 {
                        sum += up[p * 2 + i] * core[(i * 2 + j) * 6 + k] * down[j * 3 + q];
                    }
                }
                let index = (p * 3 + q) * 6 + k;
                assert_eq!(a[index], 0.25 + sum * 0.5);
                assert_eq!(b[index], 0.25 - sum * sum * 0.25);
            }
        }
    }
    for bad in [[4, 3, 3, 2], [4, 2, 2, 3], [2, 3, 2, 3]] {
        assert!(patched(&bad, &con, 1.).is_err());
        assert!(patched(&bad, &hada, 1.).is_err());
    }
    hada.list.remove(5);
    assert!(patched(&base, &hada, 1.).is_err());
    con.list.pop();
    con.list.push(("lora_unet_layer.lora_mid.weight".into(), vec![1, 4, 2, 3], core));
    assert!(patched(&base, &con, 1.).is_err());
    Ok(())
}

#[test]
fn loha_multiplies_both_products_before_scaling() -> Result<()> {
    let mut t = Writer::new(1);
    let (rows, cols, r) = (13, 1283, 3);
    for (key, shape) in [("w1_a", [rows, r]), ("w1_b", [r, cols]), ("w2_a", [rows, r]), ("w2_b", [r, cols])] {
        t.add(&format!("unet.layer.hada_{key}"), &shape, 1., 0.);
    }
    t.add("unet.layer.alpha", &[1], 0., 1.5);
    let values = patched(&[rows, cols], &t, -0.5)?;
    let product = |start: usize, i: usize, j: usize| {
        (0..r)
            .map(|k| t.list[start].2[i * r + k] * t.list[start + 1].2[k * cols + j])
            .sum::<f32>()
    };
    for (n, &v) in values.iter().enumerate() {
        let (i, j) = (n / cols, n % cols);
        assert_eq!(v, 0.25 - 0.25 * (product(0, i, j) * product(2, i, j)));
    }
    t.add("unet.layer.lora_A.weight", &[r, cols], 0., 1.);
    assert!(patched(&[rows, cols], &t, 1.).is_err());
    t.list.pop();
    t.list.remove(1);
    assert!(patched(&[rows, cols], &t, 1.).is_err());
    Ok(())
}

#[test]
fn lokr_full_and_factored_leave_the_same_kronecker_product() -> Result<()> {
    for left in [false, true] {
        for right in [false, true] {
            let mut t = Writer::new(6);
            for (k, factored, rows, cols) in [(1, left, 3, 2), (2, right, 5, 4)] {
                let a = (0..rows).map(|x| x as f32 + 1.).collect::<Vec<_>>();
                let b = (0..cols).map(|i| i as f32 - 1.).collect::<Vec<_>>();
                let name = format!("lycoris_layer.lokr_w{k}");
                if factored {
                    t.list.push((format!("{name}_a"), vec![rows, 1], a));
                    t.list.push((format!("{name}_b"), vec![1, cols], b));
                } else {
                    let w = (0..rows * cols).map(|i| a[i / cols] * b[i % cols]).collect();
                    t.list.push((name, vec![rows, cols], w));
                }
            }
            t.add("lycoris_layer.alpha", &[1], 0., 2.);
            let weights = patched(&[15, 8], &t, -0.5)?;
            let scale = if left || right { -1. } else { -0.5 };
            for (i, &v) in weights.iter().enumerate() {
                let (r, c) = (i / 8, i % 8);
                let a = (r / 5 + 1) as f32 * ((c / 4) as f32 - 1.);
                let b = (r % 5 + 1) as f32 * ((c % 4) as f32 - 1.);
                assert_eq!(v, 0.25 + scale * a * b);
            }
            assert!(patched(&[5, 24], &t, 1.).is_err());
            // A full factor and its decomposition are mutually exclusive.
            // Adding a duplicate key would only overwrite the original tensor.
            if left {
                t.add("lycoris_layer.lokr_w1", &[3, 2], 0., 1.);
            } else {
                t.add("lycoris_layer.lokr_w1_b", &[1, 2], 0., 1.);
            }
            assert!(patched(&[15, 8], &t, 1.).is_err());
        }
    }
    Ok(())
}

#[test]
fn lokr_spatial_core_uses_the_right_factor() -> Result<()> {
    let mut t = Writer::new(6);
    t.list.push(("unet.layer.lokr_w1".into(), vec![1, 2], vec![1., -1.]));
    t.list.push(("unet.layer.lokr_w2_a".into(), vec![1, 2], vec![1., 3.]));
    t.list.push(("unet.layer.lokr_w2_b".into(), vec![1, 1], vec![2.]));
    t.list.push(("unet.layer.lokr_t2".into(), vec![1, 1, 1, 2], vec![-1., 1.]));
    assert_eq!(
        patched(&[2, 2, 1, 2], &t, 0.5)?,
        [-0.75, 1.25, 1.25, -0.75, -2.75, 3.25, 3.25, -2.75]
    );
    assert!(patched(&[2, 2, 2, 1], &t, 0.5).is_err());
    Ok(())
}
