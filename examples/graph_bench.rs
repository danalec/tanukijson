// SPDX-License-Identifier: AGPL-3.0-only

//! End-to-end benchmark of `tanukijson::graph` (`bpath` / `bpath-simd`):
//! 1. Zero-DOM NDJSON edge graph ingestion (200k edges on 50k vertices)
//! 2. Sub-millisecond `shortest_path`, `driving_distance`, `k_nearest`, `voronoi`, and parallel OD matrix
//! 3. Zero-DOM GeoJSON `LineString` spatial graph ingestion + Haversine routing
//! 4. `PackBuilder::add_ndjson_auto_clustered` (Voronoi over `JsonSig512`) vs unclustered `.tvj` pruning

#[cfg(not(any(feature = "graph", feature = "graph-simd")))]
fn main() {
    eprintln!("Enable `--features graph` or `--features graph-simd` to run graph_bench.");
}

#[cfg(any(feature = "graph", feature = "graph-simd"))]
fn main() {
    use std::fmt::Write as _;
    use std::time::Instant;
    use tanukijson::graph::{
        CsrGraph, GeoMetric, JsonGraph, Options, PiecewiseLinearProfile, SignedJsonGraph,
        TeslaValveConfig, TurnRule, TurnTable, backend_name, detected_kernel_name,
    };
    use tanukijson::tesla::{JsonMask, PackBuilder, build_query512_any};
    use tanukijson::venturi::SelectionMask;

    println!(
        "=== tanukijson::graph benchmark (backend: {}, kernel: {}) ===",
        backend_name(),
        detected_kernel_name()
    );

    let side = 224u32;
    let mut ndjson = String::with_capacity(10 * 1024 * 1024);
    let mut edge_count = 0usize;
    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            let w1 = 10 + ((u.wrapping_mul(2654435761) >> 24) % 90);
            if c + 1 < side {
                let v = u + 1;
                let _ = writeln!(ndjson, "{{\"u\":{u},\"v\":{v},\"w\":{w1}}}");
                edge_count += 1;
            }
            if r + 1 < side {
                let v = u + side;
                let w2 = 10 + ((u.wrapping_mul(2246822519) >> 24) % 90);
                let _ = writeln!(ndjson, "{{\"u\":{u},\"v\":{v},\"w\":{w2}}}");
                edge_count += 1;
            }
        }
    }
    let mb = ndjson.len() as f64 / (1024.0 * 1024.0);
    println!(
        "\n[1] Grid NDJSON: {} nodes, {} undirected edges ({:.2} MiB)",
        side * side,
        edge_count,
        mb
    );

    let t0 = Instant::now();
    let g =
        JsonGraph::from_ndjson_u32_edges_bytes(ndjson.as_bytes(), "/u", "/v", Some("/w"), false)
            .unwrap();
    let dt_ingest = t0.elapsed();
    println!(
        "    Zero-DOM Venturi -> CsrGraph: {:.2} ms ({:.2} MB/s) | {} CSR arcs",
        dt_ingest.as_secs_f64() * 1e3,
        mb / dt_ingest.as_secs_f64(),
        g.num_edges()
    );

    let _ = g.shortest_path(0, side * side - 1).unwrap();

    let iters = 20usize;
    let t1 = Instant::now();
    let mut last_cost = 0.0;
    for _ in 0..iters {
        let (c, _) = g.shortest_path(0, side * side - 1).unwrap().unwrap();
        last_cost = c;
    }
    println!(
        "    shortest_path (0 -> {}): {:.3} ms/query (cost = {:.0})",
        side * side - 1,
        t1.elapsed().as_secs_f64() * 1e3 / iters as f64,
        last_cost
    );

    let _ = g.bi_csr();
    let t_bi = Instant::now();
    for _ in 0..iters {
        let (c, _) = g
            .shortest_path_bidirectional(0, side * side - 1)
            .unwrap()
            .unwrap();
        assert_eq!(c, last_cost);
    }
    println!(
        "    shortest_path_bidirectional (0 -> {}): {:.3} ms/query",
        side * side - 1,
        t_bi.elapsed().as_secs_f64() * 1e3 / iters as f64
    );

    let t_lm = Instant::now();
    let landmarks = g.build_landmarks(16).unwrap();
    let dt_lm = t_lm.elapsed();
    let t_alt = Instant::now();
    for _ in 0..iters {
        let (c, _) = g
            .shortest_path_alt(&landmarks, 0, side * side - 1)
            .unwrap()
            .unwrap();
        assert_eq!(c, last_cost);
    }
    let t_bialt = Instant::now();
    for _ in 0..iters {
        let (c, _) = g
            .shortest_path_bidirectional_alt(&landmarks, 0, side * side - 1)
            .unwrap()
            .unwrap();
        assert_eq!(c, last_cost);
    }
    println!(
        "    Landmarks(16) build: {:.2} ms | ALT: {:.3} ms/query | Bi-ALT: {:.3} ms/query",
        dt_lm.as_secs_f64() * 1e3,
        t_alt.elapsed().as_secs_f64() * 1e3 / iters as f64,
        t_bialt.elapsed().as_secs_f64() * 1e3 / iters as f64,
    );

    let cg = g.compact_csr().unwrap();
    let csr_bytes =
        std::mem::size_of_val(g.csr().offsets()) + std::mem::size_of_val(g.csr().edges());
    let t_csp = Instant::now();
    for _ in 0..iters {
        let (c, _) = g
            .shortest_path_compact(0, side * side - 1)
            .unwrap()
            .unwrap();
        assert_eq!(c, last_cost as f32);
    }
    let mut cdist = vec![f32::INFINITY; g.num_nodes() as usize];
    let t_csssp = Instant::now();
    for _ in 0..iters {
        let _ = g.sssp_compact_into(0, &mut cdist, None).unwrap();
    }
    println!(
        "    CompactGraph (f32 8B/arc): {:.2} MiB vs {:.2} MiB CSR | sp: {:.3} ms | sssp: {:.3} ms",
        cg.memory_bytes() as f64 / (1024.0 * 1024.0),
        csr_bytes as f64 / (1024.0 * 1024.0),
        t_csp.elapsed().as_secs_f64() * 1e3 / iters as f64,
        t_csssp.elapsed().as_secs_f64() * 1e3 / iters as f64,
    );

    let turns = TurnTable::new(
        [
            TurnRule::forbidden(0, 1, 2),
            TurnRule::penalty(0, side, side + 1, 25.0),
        ],
        f64::INFINITY,
    )
    .unwrap();
    let t_turn = Instant::now();
    let (tcost, _) = g
        .shortest_path_with_turns(&turns, 0, side * side - 1)
        .unwrap()
        .unwrap();
    let dt_turn = t_turn.elapsed();
    let rush = PiecewiseLinearProfile::new([(0.0, 1.0), (5000.0, 1.5)], Some(20_000.0)).unwrap();
    let edges = g.csr().edges();
    let t_td = Instant::now();
    let (td_arr, _) = g
        .shortest_path_time_dependent(0, side * side - 1, 100.0, |ei, t| {
            edges[ei].w * rush.eval(t)
        })
        .unwrap()
        .unwrap();
    let dt_td = t_td.elapsed();
    println!(
        "    turns: {:.3} ms (cost = {:.0}) | time-dependent FIFO: {:.3} ms (arr = {:.1})",
        dt_turn.as_secs_f64() * 1e3,
        tcost,
        dt_td.as_secs_f64() * 1e3,
        td_arr
    );

    let center = (side / 2) * side + (side / 2);
    let t2 = Instant::now();
    let mut settled = 0u32;
    for _ in 0..iters {
        let (res, _) = g.driving_distance(&[center], 800.0).unwrap();
        settled = res.settled_count;
    }
    println!(
        "    driving_distance (budget=800): {:.3} ms/query ({settled} nodes settled)",
        t2.elapsed().as_secs_f64() * 1e3 / iters as f64
    );

    let t3 = Instant::now();
    for _ in 0..iters {
        let _ = g.k_nearest(&[center], 500, f64::INFINITY).unwrap();
    }
    println!(
        "    k_nearest (k=500): {:.3} ms/query",
        t3.elapsed().as_secs_f64() * 1e3 / iters as f64
    );

    let seeds: Vec<u32> = (0..64u32).map(|k| (k * 781) % (side * side)).collect();
    let t4 = Instant::now();
    let mut vor_exec = "";
    for _ in 0..iters {
        let (res, _) = g.voronoi(&seeds, None, f64::INFINITY).unwrap();
        vor_exec = res.executor_used.as_str();
    }
    println!(
        "    voronoi (64 seeds, full 50k graph): {:.3} ms/query (executor: {vor_exec})",
        t4.elapsed().as_secs_f64() * 1e3 / iters as f64
    );

    let mut d_buf = vec![f64::INFINITY; g.num_nodes() as usize];
    let mut root_buf = vec![0u32; g.num_nodes() as usize];
    let t4b = Instant::now();
    let mut vor_into_exec = "";
    for _ in 0..iters {
        let res = g
            .voronoi_into(&seeds, None, &mut d_buf, &mut root_buf)
            .unwrap();
        vor_into_exec = res.executor_used.as_str();
    }
    println!(
        "    voronoi_into (64 seeds, zero-alloc SoA): {:.3} ms/query (executor: {vor_into_exec})",
        t4b.elapsed().as_secs_f64() * 1e3 / iters as f64
    );

    let sources: Vec<u32> = (0..64u32).map(|k| (k * 733) % (side * side)).collect();
    let targets: Vec<u32> = (0..64u32).map(|k| (k * 997 + 13) % (side * side)).collect();
    let t5 = Instant::now();
    let mat = g.od_cost_matrix_par(&sources, &targets, 4000.0).unwrap();
    let dt_od = t5.elapsed();
    let finite_pairs = mat.iter().flatten().filter(|v| v.is_finite()).count();
    println!(
        "    od_cost_matrix_par (64x64 = 4096 pairs, budget=4000): {:.2} ms ({finite_pairs} reachable)",
        dt_od.as_secs_f64() * 1e3
    );

    let mut geo = String::from("{\"type\":\"FeatureCollection\",\"features\":[");
    for r in 0..100usize {
        if r > 0 {
            geo.push(',');
        }
        let lat = -23.5 + (r as f64) * 0.001;
        geo.push_str(
            "{\"type\":\"Feature\",\"geometry\":{\"type\":\"LineString\",\"coordinates\":[",
        );
        for c in 0..100usize {
            if c > 0 {
                geo.push(',');
            }
            let lon = -46.6 + (c as f64) * 0.001;
            let _ = write!(geo, "[{lon:.5},{lat:.5}]");
        }
        geo.push_str("]}}");
    }
    for c in 0..100usize {
        let lon = -46.6 + (c as f64) * 0.001;
        geo.push_str(
            ",{\"type\":\"Feature\",\"geometry\":{\"type\":\"LineString\",\"coordinates\":[",
        );
        for r in 0..100usize {
            if r > 0 {
                geo.push(',');
            }
            let lat = -23.5 + (r as f64) * 0.001;
            let _ = write!(geo, "[{lon:.5},{lat:.5}]");
        }
        geo.push_str("]}}");
    }
    geo.push_str("]}");
    let tg0 = Instant::now();
    let gg = JsonGraph::from_geojson_linestrings_bytes(
        geo.as_bytes(),
        GeoMetric::HaversineMetersInt,
        false,
    )
    .unwrap();
    let dt_geo = tg0.elapsed();
    let tg1 = Instant::now();
    let (gdist, gpath) = gg.shortest_path(0, gg.num_nodes() - 1).unwrap().unwrap();
    let dt_gq = tg1.elapsed();
    let tg2 = Instant::now();
    let (gdist_a, gpath_a) = gg
        .shortest_path_geo_astar(0, gg.num_nodes() - 1)
        .unwrap()
        .unwrap();
    let dt_ga = tg2.elapsed();
    assert_eq!(gdist_a, gdist);
    println!(
        "\n[2] GeoJSON FeatureCollection ({:.2} MiB): {} nodes, {} arcs | ingest {:.2} ms | route {:.3} ms | geo_astar {:.3} ms ({:.0} m, {} hops)",
        geo.len() as f64 / (1024.0 * 1024.0),
        gg.num_nodes(),
        gg.num_edges(),
        dt_geo.as_secs_f64() * 1e3,
        dt_gq.as_secs_f64() * 1e3,
        dt_ga.as_secs_f64() * 1e3,
        gdist,
        gpath_a.len().min(gpath.len())
    );

    let mut logs = String::with_capacity(6 * 1024 * 1024);
    for i in 0..40_000usize {
        let (svc, msg) = if i % 200 == 0 {
            ("payment_critical_service", "gateway_deadlock_fatal_991")
        } else {
            (
                match i % 4 {
                    0 => "auth_worker",
                    1 => "ingest_router",
                    2 => "cache_sweeper",
                    _ => "metrics_sink",
                },
                "routine_heartbeat_ok_nominal",
            )
        };
        let _ = writeln!(
            logs,
            "{{\"ts\":{},\"service\":\"{svc}\",\"msg\":\"{msg}\",\"req_id\":{i}}}",
            1_700_000_000 + i
        );
    }
    let mut b_un = PackBuilder::new();
    let tu0 = Instant::now();
    b_un.add_ndjson_blocks(logs.as_bytes(), 64 * 1024);
    let dt_un_build = tu0.elapsed();
    let st_un = b_un.finish();

    let mut b_auto = PackBuilder::new();
    let ta0 = Instant::now();
    let clusters = b_auto
        .add_ndjson_auto_clustered(logs.as_bytes(), 64 * 1024)
        .unwrap();
    let dt_auto_build = ta0.elapsed();
    let st_auto = b_auto.finish();

    let qsig = tanukijson::tesla::ngram::build_sig512(b"gateway_deadlock_fatal_991");
    let mask = JsonMask::literal(b"gateway_deadlock_fatal_991").unwrap();
    let tqu = Instant::now();
    let (h_un, s_un) = st_un
        .block_query(Some(&qsig), Some(&mask), |_, _, _, _| Some(()))
        .unwrap();
    let dt_qu = tqu.elapsed();

    let tqa = Instant::now();
    let (h_au, s_au) = st_auto
        .block_query(Some(&qsig), Some(&mask), |_, _, _, _| Some(()))
        .unwrap();
    let dt_qa = tqa.elapsed();

    println!(
        "\n[3] Tesla Voronoi Auto-Clustering (40k docs, {:.2} MiB, 1/200 rare needle, {clusters} Voronoi clusters):",
        logs.len() as f64 / (1024.0 * 1024.0)
    );
    println!(
        "    Unclustered  : build {:6.2} ms | query {:6.3} ms | hits={} | pruned {}/{} blocks | read {:.2} MiB",
        dt_un_build.as_secs_f64() * 1e3,
        dt_qu.as_secs_f64() * 1e3,
        h_un.len(),
        s_un.pruned_docs,
        st_un.manifest().docs_meta.len(),
        s_un.bytes_read as f64 / (1024.0 * 1024.0)
    );
    println!(
        "    Auto-Voronoi : build {:6.2} ms | query {:6.3} ms | hits={} | pruned {}/{} blocks | read {:.2} MiB",
        dt_auto_build.as_secs_f64() * 1e3,
        dt_qa.as_secs_f64() * 1e3,
        h_au.len(),
        s_au.pruned_docs,
        st_auto.manifest().docs_meta.len(),
        s_au.bytes_read as f64 / (1024.0 * 1024.0)
    );

    let t_fps = Instant::now();
    let fps = g.fps_waypoints(0, 16).unwrap();
    let dt_fps = t_fps.elapsed();

    let t_bc = Instant::now();
    let bc = g.brandes_betweenness(&sources, 3000.0, false).unwrap();
    let dt_bc = t_bc.elapsed();
    let peak_bc = bc.iter().copied().fold(0.0_f64, f64::max);

    let (_, phi0, _) = g.sssp(0).unwrap();
    let t_tv = Instant::now();
    let (gtv, tv_stats) = g
        .tesla_valve_graph(&phi0, &TeslaValveConfig::default())
        .unwrap();
    let dio = gtv.diodicity(&[0], &[side * side - 1]).unwrap();
    let dt_tv = t_tv.elapsed();

    let t_vj = Instant::now();
    let (_, vj_stats) = g.venturi_throat_join(&sources, &targets).unwrap();
    let dt_vj = t_vj.elapsed();

    println!("\n[4] bpath-rs v0.5.0 Analytics & Tesla/Venturi Fluidics (50k grid):");
    println!(
        "    fps_waypoints(16): {:.2} ms ({} settled) | brandes_betweenness(64 seeds, R=3000): {:.2} ms (peak={peak_bc:.1})",
        dt_fps.as_secs_f64() * 1e3,
        fps.settled_count,
        dt_bc.as_secs_f64() * 1e3,
    );
    println!(
        "    tesla_valve + diodicity: {:.2} ms (rectified={} arcs, ratio={:.2}x, eff={:.3}) | venturi_throat_join(64x64): {:.2} ms ({} solves)",
        dt_tv.as_secs_f64() * 1e3,
        tv_stats.rectified_arcs,
        dio.diodicity_ratio,
        dio.rectification_efficiency,
        dt_vj.as_secs_f64() * 1e3,
        vj_stats.graph_solves_executed,
    );

    // [5] Wave 2: CSA64 Quorum Sieve, O(1) Dynamic Closures + 0 ns ALT, Theorem-52 Hub-Rendezvous,
    //     Zero-Alloc Batch Solvers, SignedJsonGraph (SPFA + Johnson), and Dual-Edge Bi-MitM RCSPP.
    let n_mask_rows = 262_144usize;
    let m_preds = 16usize;
    let pred_masks: Vec<SelectionMask> = (0..m_preds)
        .map(|p| {
            let mut sm = SelectionMask::none(n_mask_rows);
            let words = sm.words.len();
            for (wi, slot) in sm.words.iter_mut().enumerate().take(words) {
                *slot = (wi as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .rotate_left((p * 7) as u32);
            }
            sm
        })
        .collect();
    let pred_refs: Vec<&SelectionMask> = pred_masks.iter().collect();
    let t_q_csa = Instant::now();
    let mut csa_ones = 0usize;
    for _ in 0..50 {
        let qm = SelectionMask::quorum_at_least(&pred_refs, 10, None);
        csa_ones = qm.count_ones();
    }
    let dt_q_csa = t_q_csa.elapsed().as_secs_f64() * 1e3 / 50.0;

    let t_q_scalar = Instant::now();
    let mut scalar_ones = 0usize;
    for r in 0..n_mask_rows {
        let mut hits = 0usize;
        for pm in &pred_masks {
            hits += usize::from(pm.is_set(r));
        }
        if hits >= 10 {
            scalar_ones += 1;
        }
    }
    let dt_q_scalar = t_q_scalar.elapsed().as_secs_f64() * 1e3;
    assert_eq!(csa_ones, scalar_ones);

    let qs5 = build_query512_any(&[
        "auth_worker",
        "ingest_router",
        "cache_sweeper",
        "metrics_sink",
        "routine_heartbeat",
    ])
    .unwrap();
    let t_tq = Instant::now();
    let (_, st_tq) = st_auto
        .block_query_quorum(&qs5, 3, None, |_, _, _, _| Option::<()>::None)
        .unwrap();
    let dt_tq = t_tq.elapsed().as_secs_f64() * 1e3;

    // Dynamic O(1) street closure + Bi-ALT vs full CsrGraph rebuild + Landmarks rebuild
    let mut g_dyn = g.clone();
    let mid_u = center;
    let mid_v = center + 1;
    let dyn_iters = 200usize;
    let t_dyn = Instant::now();
    let mut dyn_cost = 0.0;
    for step in 0..dyn_iters {
        if step % 2 == 0 {
            let _ = g_dyn.close_undirected_edge(mid_u, mid_v).unwrap();
        } else {
            let _ = g_dyn
                .set_undirected_edge_weight(mid_u, mid_v, 120.0)
                .unwrap();
        }
        let (c, _) = g_dyn
            .shortest_path_bidirectional_alt(&landmarks, 0, side * side - 1)
            .unwrap()
            .unwrap();
        dyn_cost = c;
    }
    let dt_dyn_step = t_dyn.elapsed().as_secs_f64() * 1e3 / dyn_iters as f64;

    let base_csr = g.base_csr();
    let base_off = base_csr.offsets();
    let base_edg = base_csr.edges();
    let n_nodes = g.num_nodes() as usize;
    let t_rebuild = Instant::now();
    let mut rebuilt_off = Vec::with_capacity(n_nodes + 1);
    let mut rebuilt_edg = Vec::with_capacity(base_edg.len());
    rebuilt_off.push(0u32);
    for u in 0..n_nodes {
        let s = base_off[u] as usize;
        let e = base_off[u + 1] as usize;
        let u32_id = u as u32;
        for &arc in &base_edg[s..e] {
            if !((u32_id == mid_u && arc.v == mid_v) || (u32_id == mid_v && arc.v == mid_u)) {
                rebuilt_edg.push(arc);
            }
        }
        rebuilt_off.push(rebuilt_edg.len() as u32);
    }
    let rebuilt_csr = CsrGraph::from_raw_csr(g.num_nodes(), rebuilt_off, rebuilt_edg).unwrap();
    let rebuilt_g = JsonGraph::from_csr(rebuilt_csr, false);
    let rebuilt_lm = rebuilt_g.build_landmarks(16).unwrap();
    let _ = rebuilt_g
        .shortest_path_bidirectional_alt(&rebuilt_lm, 0, side * side - 1)
        .unwrap();
    let dt_full_rebuild = t_rebuild.elapsed().as_secs_f64() * 1e3;

    // Bounded OD: unilateral `od_cost_matrix_flat_into` vs Theorem-52 `od_cost_matrix_rendezvous_into` (`64x64`, `budget = 4000`, matching Section [1])
    let mut flat_64 = vec![0.0_f64; sources.len() * targets.len()];
    let t_od_uni = Instant::now();
    g.od_cost_matrix_flat_into(&sources, &targets, 4000.0, &mut flat_64)
        .unwrap();
    let dt_od_uni = t_od_uni.elapsed().as_secs_f64() * 1e3;

    let mut rdv_64 = vec![0.0_f64; sources.len() * targets.len()];
    let t_od_rdv = Instant::now();
    g.od_cost_matrix_rendezvous_into(&sources, &targets, 4000.0, &mut rdv_64)
        .unwrap();
    let dt_od_rdv = t_od_rdv.elapsed().as_secs_f64() * 1e3;
    let rdv_hits = rdv_64.iter().filter(|x| x.is_finite()).count();
    for i in 0..flat_64.len() {
        if flat_64[i].is_finite() || rdv_64[i].is_finite() {
            assert!((flat_64[i] - rdv_64[i]).abs() < 1e-9);
        }
    }

    let od_s128: Vec<u32> = (0..128u32).map(|k| (k * 389) % (side * side)).collect();

    // Batch SSSP (`f64` & `CompactGraph f32`) + k-NN CSR
    let batch_srcs = &sources[..16];
    let mut batch_f64 = vec![0.0_f64; batch_srcs.len() * (g.num_nodes() as usize)];
    let t_bf64 = Instant::now();
    g.solve_batch_into(batch_srcs, &Options::default(), -1, &mut batch_f64, None)
        .unwrap();
    let dt_bf64 = t_bf64.elapsed().as_secs_f64() * 1e3;

    let mut batch_f32 = vec![0.0_f32; batch_srcs.len() * (g.num_nodes() as usize)];
    let t_bf32 = Instant::now();
    g.solve_batch_compact_into(batch_srcs, -1, &mut batch_f32, None)
        .unwrap();
    let dt_bf32 = t_bf32.elapsed().as_secs_f64() * 1e3;

    let t_knn = Instant::now();
    let knn_csr = g.knn_csr(&od_s128, 16, f64::INFINITY, false).unwrap();
    let dt_knn = t_knn.elapsed().as_secs_f64() * 1e3;

    // SignedJsonGraph (5,000 nodes DAG-like signed lattice with negative discount edges)
    let mut signed_nd = String::with_capacity(512 * 1024);
    for r in 0..50u32 {
        for c in 0..100u32 {
            let u = r * 100 + c;
            if c + 1 < 100 {
                let w: f64 = if (u % 11) == 0 { -2.5 } else { 8.0 };
                let _ = writeln!(signed_nd, "{{\"u\":{u},\"v\":{},\"w\":{w:.1}}}", u + 1);
            }
            if r + 1 < 50 {
                let w: f64 = if (u % 17) == 0 { -1.5 } else { 7.0 };
                let _ = writeln!(signed_nd, "{{\"u\":{u},\"v\":{},\"w\":{w:.1}}}", u + 100);
            }
        }
    }
    let t_sg = Instant::now();
    let sg = SignedJsonGraph::from_ndjson_u32_edges(&signed_nd, "/u", "/v", Some("/w")).unwrap();
    let dt_sg_build = t_sg.elapsed().as_secs_f64() * 1e3;
    let t_sg_q = Instant::now();
    let (sg_cost, _) = sg.shortest_path(0, 4999).unwrap().unwrap();
    let dt_sg_q = t_sg_q.elapsed().as_secs_f64() * 1e3;

    println!("\n[5] Wave 2 bpath-rs Optimizations:");
    println!(
        "    Venturi CSA64 quorum (262k rows x 16 preds, >=10): {:.3} ms vs {:.3} ms scalar ({:.1}x) | hits={csa_ones} | Tesla quorum blocks pruned={}",
        dt_q_csa,
        dt_q_scalar,
        dt_q_scalar / dt_q_csa.max(1e-9),
        st_tq.pruned_docs,
    );
    let _ = dt_tq;
    println!(
        "    Dynamic O(1) closure + Bi-ALT: {:.3} ms/step (0 ns rebuild, cost={dyn_cost:.0}) vs {:.2} ms full CSR+Landmarks rebuild ({:.0}x)",
        dt_dyn_step,
        dt_full_rebuild,
        dt_full_rebuild / dt_dyn_step.max(1e-9),
    );
    println!(
        "    Theorem-52 Hub-Rendezvous OD (64x64, R=4000): {:.2} ms vs {:.2} ms unilateral ({:.2}x, hits={rdv_hits})",
        dt_od_rdv,
        dt_od_uni,
        dt_od_uni / dt_od_rdv.max(1e-9),
    );
    println!(
        "    solve_batch(16x50k): f64 {:.2} ms | Compact f32 {:.2} ms | knn_csr(128x16): {:.2} ms (nnz={}) | SignedJsonGraph(5k) build {:.2} ms, sp {:.3} ms (cost={sg_cost:.1})",
        dt_bf64,
        dt_bf32,
        dt_knn,
        knn_csr.indices.len(),
        dt_sg_build,
        dt_sg_q,
    );

    // -------------------------------------------------------------------------
    // [6] Wave 3: Fredkin BitmaskPredicateTape + Bonsai-2 WH-D Soft-L1 CSA64 +
    //     Occ3 Peeling + Balanced 3-Switch OT + SV-GJK++ DSS GeoJSON + Pseudotime
    // -------------------------------------------------------------------------
    use tanukijson::bitmask_tape::{BitmaskPredicate, BitmaskPredicateTape};
    use tanukijson::graph::{DistrictMode, PseudotimePrecision};
    use tanukijson::venturi::{WhSoftL1Config, WhSoftL1Index};

    // (a) Fredkin BitmaskPredicateTape 512-row evaluation across 262,144 rows
    let fred_pred = BitmaskPredicate::xor(
        BitmaskPredicate::ite(
            BitmaskPredicate::and(
                BitmaskPredicate::var(0),
                BitmaskPredicate::not(BitmaskPredicate::var(1)),
            ),
            BitmaskPredicate::or(BitmaskPredicate::var(2), BitmaskPredicate::var(3)),
            BitmaskPredicate::xor(BitmaskPredicate::var(4), BitmaskPredicate::var(5)),
        ),
        BitmaskPredicate::ite(
            BitmaskPredicate::var(6),
            BitmaskPredicate::var(7),
            BitmaskPredicate::not(BitmaskPredicate::var(2)),
        ),
    );
    let fred_tape = BitmaskPredicateTape::compile(&fred_pred);
    let mut fred_out = SelectionMask::none(0);
    let t_fred = Instant::now();
    for _ in 0..20 {
        fred_out.eval_predicate_tape(&fred_tape, &pred_refs[..8], n_mask_rows);
    }
    let dt_fred = t_fred.elapsed().as_secs_f64() * 1e3 / 20.0;
    let fred_hits = fred_out.count_ones();

    // (b) Bonsai-2 WH-D Preconditioned Soft-L1 CSA64 vs Brute-Force on 16,384 x 16-D Vectors (with 60x outlier channel!)
    let wh_rows = 16_384usize;
    let wh_dim = 16usize;
    let mut wh_flat = Vec::with_capacity(wh_rows * wh_dim);
    for r in 0..wh_rows {
        let ph = (r as f64) * 0.031;
        for m in 0..wh_dim {
            let scale = if m == 2 { 60.0 } else { 1.0 };
            wh_flat.push(scale * (ph * ((m + 1) as f64)).sin());
        }
    }
    let t_wh_b = Instant::now();
    let wh_idx =
        WhSoftL1Index::from_rows(wh_dim, wh_flat.clone(), None, WhSoftL1Config::default()).unwrap();
    let dt_wh_build = t_wh_b.elapsed().as_secs_f64() * 1e3;
    let mut wh_q = [0.0_f64; 16];
    wh_q.copy_from_slice(&wh_flat[777 * wh_dim..778 * wh_dim]);
    wh_q[0] += 0.08;
    wh_q[2] += 0.25;

    let t_wh_q = Instant::now();
    let mut wh_hits_len = 0usize;
    let mut wh_stats = Default::default();
    for _ in 0..50 {
        let (h, st) = wh_idx.query_within_budget(&wh_q, 0.05, 1.25).unwrap();
        wh_hits_len = h.len();
        wh_stats = st;
    }
    let dt_wh_q = t_wh_q.elapsed().as_secs_f64() * 1e3 / 50.0;

    let t_wh_bf = Instant::now();
    let mut bf_hits_len = 0usize;
    for _ in 0..50 {
        bf_hits_len = (0..wh_rows)
            .filter(|&r| wh_idx.exact_soft_l1(r, &wh_q, 0.05) <= 1.25 + 1e-12)
            .count();
    }
    let dt_wh_bf = t_wh_bf.elapsed().as_secs_f64() * 1e3 / 50.0;
    assert_eq!(wh_hits_len, bf_hits_len);

    // (c) Occ3Tree XOR-leaf peeling (50k grid), Balanced 3-Switch OT (8 shards on 50k grid),
    //     Pseudotime (16 waypoints, f32 CompactGraph on 50k grid), and SV-GJK++ 48B DSS on 10k GeoJSON
    let t_peel = Instant::now();
    let peel_res = g.peel_leaf_trees();
    let dt_peel = t_peel.elapsed().as_secs_f64() * 1e3;

    let t_part = Instant::now();
    let part_res = g
        .balanced_partition(
            Some(&sources[..8]),
            8,
            None,
            None,
            DistrictMode::Horizon3Switch,
        )
        .unwrap();
    let dt_part = t_part.elapsed().as_secs_f64() * 1e3;

    let t_pt = Instant::now();
    let pt_res = g
        .pseudotime(0, 16, PseudotimePrecision::F32, 20, 1e-5)
        .unwrap();
    let dt_pt = t_pt.elapsed().as_secs_f64() * 1e3;

    // Coherent convex GeoJSON query polygon near corner `(-46.60, -23.50)` on 10,000-node GeoJSON graph (`100` hits inside, `9,900` outside!)
    let geo_poly = [
        [-46.6005, -23.5005],
        [-46.5905, -23.5005],
        [-46.5905, -23.4905],
        [-46.6005, -23.4905],
    ];
    let t_gjk = Instant::now();
    let (gjk_hits, dss_exits) = gg.nodes_within_convex_polygon_gjk(&geo_poly, 0.0).unwrap();
    let dt_gjk = t_gjk.elapsed().as_secs_f64() * 1e3;

    println!("\n[6] Wave 3 bpath-qft & Fredkin Optimizations:");
    println!(
        "    Fredkin BitmaskPredicateTape (262k rows, 8 vars, {} ops): {:.3} ms (hits={fred_hits})",
        fred_tape.ops.len(),
        dt_fred,
    );
    println!(
        "    Bonsai-2 WH-D Soft-L1 CSA64 (16k x 16D, 60x outlier, crest {:.1} -> {:.1}): {:.3} ms vs {:.3} ms brute-force ({:.1}x, exact_evals={}/{}, hits={wh_hits_len}, build {:.2} ms)",
        wh_stats.raw_span_crest_ratio,
        wh_stats.wh_span_crest_ratio,
        dt_wh_q,
        dt_wh_bf,
        dt_wh_bf / dt_wh_q.max(1e-9),
        wh_stats.exact_evals,
        wh_rows,
        dt_wh_build,
    );
    println!(
        "    Occ3 XOR-leaf 2-core peel (50k): {:.2} ms (core={}) | Balanced 3-Switch OT (8 shards, 50k): {:.2} ms (max_ov={:.1}, 2sw={}, 3sw={})",
        dt_peel,
        peel_res.core_vertices.len(),
        dt_part,
        part_res.stats.max_overload,
        part_res.stats.two_switches,
        part_res.stats.three_switches,
    );
    println!(
        "    Pseudotime Compact f32 (16 wp, 50k): {:.2} ms ({} iters) | GeoJSON SV-GJK++ 48B DSS (10k nodes): {:.3} ms (hits={}, DSS 1-probe exits={})",
        dt_pt,
        pt_res.iterations,
        dt_gjk,
        gjk_hits.len(),
        dss_exits,
    );
}
