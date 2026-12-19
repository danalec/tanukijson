// SPDX-License-Identifier: Apache-2.0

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
        GeoMetric, JsonGraph, PiecewiseLinearProfile, TurnRule, TurnTable, backend_name,
        detected_kernel_name,
    };
    use tanukijson::tesla::{JsonMask, PackBuilder};

    println!(
        "=== tanukijson::graph benchmark (backend: {}, kernel: {}) ===",
        backend_name(),
        detected_kernel_name()
    );

    // 1. Generate 224x224 = 50,176-node road-like grid (~200k directed edges) as NDJSON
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

    // Warm up TLS workspace
    let _ = g.shortest_path(0, side * side - 1).unwrap();

    // Point-to-point shortest path (corner-to-corner)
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

    // bpath v0.2.0: Bidirectional Dijkstra, Landmarks(16) + ALT + Bi-ALT, CompactGraph (f32 8B/arc)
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

    // Turn-restricted & FIFO time-dependent routing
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

    // Bounded driving distance (budget = 800)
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

    // k-NN (k = 500)
    let t3 = Instant::now();
    for _ in 0..iters {
        let _ = g.k_nearest(&[center], 500, f64::INFINITY).unwrap();
    }
    println!(
        "    k_nearest (k=500): {:.3} ms/query",
        t3.elapsed().as_secs_f64() * 1e3 / iters as f64
    );

    // Multi-source Voronoi (64 seeds)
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

    // Parallel 64x64 OD matrix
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

    // 2. GeoJSON FeatureCollection ingestion (2,000 LineStrings = 20k segments)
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

    // 3. PackBuilder::add_ndjson_auto_clustered vs unclustered (40k docs, 1/200 rare pattern)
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
}
