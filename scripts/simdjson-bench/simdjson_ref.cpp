#include "simdjson.h"
#ifdef BENCH_INCLUDE_SIMDJSON_CPP
#include "simdjson.cpp"
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace simdjson;
using clk = std::chrono::steady_clock;

struct WorkerCtx {
  ondemand::parser od;
  dom::parser dom;
  std::unordered_map<std::string, std::pair<double, uint64_t>> amz_map;
  std::vector<uint64_t> ids;
  WorkerCtx() {
    od.threaded = false;
    dom.threaded = false;
  }
};

class PersistentPool {
public:
  explicit PersistentPool(size_t n_threads)
      : n_(std::max<size_t>(1, n_threads)), workers_(n_) {
    threads_.reserve(n_ > 0 ? n_ - 1 : 0);
    for (size_t wi = 1; wi < n_; ++wi) {
      threads_.emplace_back([this, wi]() { worker_loop(wi); });
    }
    prewarm();
  }

  ~PersistentPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      cv_work_.notify_all();
    }
    for (auto& t : threads_) {
      if (t.joinable()) t.join();
    }
  }

  size_t size() const { return n_; }

  void prewarm() {
    run([](size_t, WorkerCtx&) {});
  }

  template <typename Fn>
  void run(Fn&& fn) {
    if (n_ == 1) {
      fn(0, workers_[0]);
      return;
    }
    using FnT = std::decay_t<Fn>;
    auto trampoline = +[](void* p, size_t tid, WorkerCtx& ctx) {
      (*static_cast<FnT*>(p))(tid, ctx);
    };
    {
      std::lock_guard<std::mutex> lk(mu_);
      fn_ptr_ = trampoline;
      fn_ctx_ = &fn;
      remaining_ = n_ - 1;
      ++gen_;
      cv_work_.notify_all();
    }
    fn(0, workers_[0]);
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&]() { return remaining_ == 0; });
  }

private:
  void worker_loop(size_t wi) {
    size_t seen_gen = 0;
    for (;;) {
      void (*fp)(void*, size_t, WorkerCtx&) = nullptr;
      void* fc = nullptr;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_work_.wait(lk, [&]() { return stop_ || gen_ != seen_gen; });
        if (stop_) return;
        seen_gen = gen_;
        fp = fn_ptr_;
        fc = fn_ctx_;
      }
      fp(fc, wi, workers_[wi]);
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (--remaining_ == 0) cv_done_.notify_one();
      }
    }
  }

  size_t n_;
  std::vector<WorkerCtx> workers_;
  std::vector<std::thread> threads_;
  std::mutex mu_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  void (*fn_ptr_)(void*, size_t, WorkerCtx&) = nullptr;
  void* fn_ctx_ = nullptr;
  size_t gen_ = 0;
  size_t remaining_ = 0;
  bool stop_ = false;
};

static std::vector<std::pair<size_t, size_t>> split_ndjson_chunks(const char* data, size_t len, size_t n_chunks) {
  std::vector<std::pair<size_t, size_t>> chunks;
  if (len == 0 || n_chunks == 0) return chunks;
  size_t step = std::max<size_t>(1, len / n_chunks);
  size_t pos = 0;
  while (pos < len) {
    size_t end = (chunks.size() + 1 == n_chunks) ? len : std::min(len, pos + step);
    while (end < len && data[end] != '\n') ++end;
    if (end < len) ++end;
    chunks.emplace_back(pos, end);
    pos = end;
  }
  return chunks;
}

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
template <typename T> inline void do_not_optimize(T const& val) {
  volatile const T* p = &val;
  (void)p;
  _ReadWriteBarrier();
}
#else
template <typename T> inline void do_not_optimize(T const& val) {
  asm volatile("" : : "r,m"(val) : "memory");
}
#endif

static uint64_t fnv1a(const void* data, size_t len) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < len; ++i) {
    h ^= p[i];
    h *= 0x0100000001b3ULL;
  }
  return h;
}

template <typename Fn>
static double bench_gbps(size_t bytes, Fn&& fn, double target_batch_sec = 0.08, int trials = 7) {
  fn();
  auto t0 = clk::now();
  fn();
  double one = std::chrono::duration<double>(clk::now() - t0).count();
  size_t batch = 1;
  if (one > 1e-9 && one < target_batch_sec) {
    batch = std::min<size_t>(50000, std::max<size_t>(1, size_t(target_batch_sec / one)));
  } else if (one <= 1e-9) {
    batch = 1000;
  }
  // Warmup
  for (size_t i = 0; i < std::min<size_t>(batch, 5); ++i) fn();

  std::vector<double> gbps;
  gbps.reserve(trials);
  for (int t = 0; t < trials; ++t) {
    auto s = clk::now();
    for (size_t i = 0; i < batch; ++i) fn();
    double dt = std::chrono::duration<double>(clk::now() - s).count();
    gbps.push_back((double(bytes) * double(batch) / 1e9) / dt);
  }
  std::sort(gbps.begin(), gbps.end());
  return gbps[gbps.size() / 2];
}

struct Corpus {
  std::string name;
  padded_string padded;
  std::string raw;
};

static std::vector<std::string> canonical_corpora() {
  return {
      "apache_builds.json", "canada.json",     "citm_catalog.json",
      "github_events.json", "gsoc-2018.json",  "instruments.json",
      "marine_ik.json",     "mesh.json",       "mesh.pretty.json",
      "numbers.json",       "random.json",     "twitter.json",
      "twitterescaped.json","update-center.json"
  };
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  try {
  if (argc < 3) {
    std::cerr << "usage: " << argv[0] << " <simdjson-data/jsonexamples> <simdjson/jsonexamples> [--threads N]\n";
    return 1;
  }
  std::string data_dir = argv[1];
  std::string ex_dir = argv[2];
  size_t requested_threads = 0;
  for (int i = 3; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--threads") == 0) {
      requested_threads = size_t(std::strtoull(argv[i + 1], nullptr, 10));
      ++i;
    }
  }
  if (requested_threads == 0) {
    if (const char* env_t = std::getenv("BENCH_THREADS")) {
      requested_threads = size_t(std::strtoull(env_t, nullptr, 10));
    }
  }
  unsigned hw = std::thread::hardware_concurrency();
  size_t nthr = requested_threads > 0 ? requested_threads : (hw > 0 ? size_t(hw) : 16);
  if (nthr < 1) nthr = 1;
#ifdef BENCH_INCLUDE_SIMDJSON_CPP
  constexpr int kUnity = 1;
#else
  constexpr int kUnity = 0;
#endif
  std::cout << "SIMDJSON_IMPL=" << simdjson::get_active_implementation()->name()
            << "|threads=" << nthr << "|unity=" << kUnity << "\n";
  PersistentPool pool(nthr);

  std::vector<Corpus> corpora;
  for (const auto& name : canonical_corpora()) {
    std::string path = data_dir + "/" + name;
    padded_string p;
    auto err = padded_string::load(path).get(p);
    if (err) {
      std::cerr << "load failed " << path << ": " << err << "\n";
      return 1;
    }
    std::string raw(p.data(), p.size());
    corpora.push_back(Corpus{name, std::move(p), std::move(raw)});
  }

  dom::parser dom_p;
  ondemand::parser od_p;

  std::cout << "\n[SUITE 1-3] 14 Corpora (Stage1, DOM Padded, DOM Unpadded, Minify, Serialize)\n";
  double gm_s1 = 1.0, gm_dom = 1.0, gm_unpad = 1.0, gm_min = 1.0, gm_ser = 1.0;
  for (const auto& c : corpora) {
    size_t n = c.padded.size();
    // Pre-allocate dom parser capacity cleanly
    auto alloc_err = dom_p.allocate(n);
    if (alloc_err) return 1;

    // 1a. Stage 1 only via active implementation (already allocated by dom_p.allocate(n))
    double g_s1 = bench_gbps(n, [&]() {
      auto e = dom_p.implementation->stage1(reinterpret_cast<const uint8_t*>(c.padded.data()), n, stage1_mode::regular);
      if (e) std::abort();
      do_not_optimize(dom_p.implementation->n_structural_indexes);
    });

    // 1b. DOM Padded (reused parser)
    double g_dom = bench_gbps(n, [&]() {
      dom::element doc;
      if (dom_p.parse(c.padded).get(doc)) std::abort();
      do_not_optimize(doc);
    });

    // 1c. DOM Unpadded (bounds-safe zero-copy unpadded string)
    double g_unpad = bench_gbps(n, [&]() {
      dom::element doc;
      if (dom_p.parse_unpadded(reinterpret_cast<const uint8_t*>(c.raw.data()), n).get(doc)) std::abort();
      do_not_optimize(doc);
    });

    // 2. Minify (reused buffer)
    std::vector<char> min_buf(n + 64);
    size_t min_len = 0;
    double g_min = bench_gbps(n, [&]() {
      size_t out_l = min_buf.size();
      if (simdjson::minify(c.padded.data(), n, min_buf.data(), out_l)) std::abort();
      min_len = out_l;
      do_not_optimize(out_l);
    });

    // 3. Serialize from parsed DOM (reused internal::string_builder<> just like simdjson's own bench_dom_api.cpp)
    dom::element root;
    if (dom_p.parse(c.padded).get(root)) return 1;
    simdjson::internal::string_builder<> sb;
    sb.append(root);
    size_t ser_len = sb.str().size();
    double g_ser = bench_gbps(n, [&]() {
      sb.clear();
      sb.append(root);
      std::string_view sv = sb.str();
      do_not_optimize(sv.data());
    });

    gm_s1 *= g_s1;
    gm_dom *= g_dom;
    gm_unpad *= g_unpad;
    gm_min *= g_min;
    gm_ser *= g_ser;
    std::printf("CORPUS|%-20s|bytes=%8zu|min_len=%8zu|ser_len=%8zu|s1=%6.2f|dom=%6.2f|unpad=%6.2f|min=%6.2f|ser=%6.2f\n",
                c.name.c_str(), n, min_len, ser_len, g_s1, g_dom, g_unpad, g_min, g_ser);
  }
  double k = 1.0 / double(corpora.size());
  std::printf("GEOMEAN|14_CORPORA|s1=%6.2f|dom=%6.2f|unpad=%6.2f|min=%6.2f|ser=%6.2f\n",
              std::pow(gm_s1, k), std::pow(gm_dom, k), std::pow(gm_unpad, k), std::pow(gm_min, k), std::pow(gm_ser, k));

  // Find twitter, canada, citm
  auto find_c = [&](const std::string& nm) -> const Corpus& {
    for (const auto& c : corpora) if (c.name == nm) return c;
    std::abort();
  };
  const Corpus& tw = find_c("twitter.json");
  const Corpus& can = find_c("canada.json");
  const Corpus& citm = find_c("citm_catalog.json");

  std::cout << "\n[SUITE 4] Canonical On-Demand / Query Benchmarks\n";
  // 4.1 distinct_user_id (ondemand, ondemand at_pointer, dom)
  std::unordered_set<uint64_t> uid_set;
  std::vector<uint64_t> uids;
  auto run_duid_od = [&]() -> size_t {
    uids.clear();
    auto doc = od_p.iterate(tw.padded);
    for (ondemand::object t : doc.find_field("statuses")) {
      uids.push_back(uint64_t(t.find_field("user").find_field("id")));
      auto rt = t.find_field("retweeted_status");
      if (!rt.error()) uids.push_back(uint64_t(rt.find_field("user").find_field("id")));
    }
    do_not_optimize(uids.size());
    return uids.size();
  };
  run_duid_od();
  uid_set.insert(uids.begin(), uids.end());
  size_t distinct_cnt = uid_set.size();
  double g_duid_od = bench_gbps(tw.padded.size(), [&]() { run_duid_od(); });

  double g_duid_ptr = bench_gbps(tw.padded.size(), [&]() {
    uids.clear();
    auto doc = od_p.iterate(tw.padded);
    for (ondemand::object t : doc.find_field("statuses")) {
      uids.push_back(uint64_t(t.at_pointer("/user/id")));
      auto rt = t.at_pointer("/retweeted_status/user/id");
      if (rt.error() != NO_SUCH_FIELD) uids.push_back(uint64_t(rt));
    }
    do_not_optimize(uids.size());
  });

  double g_duid_dom = bench_gbps(tw.padded.size(), [&]() {
    uids.clear();
    dom::element doc;
    if (dom_p.parse(tw.padded).get(doc)) std::abort();
    for (dom::object t : doc["statuses"]) {
      dom::object u;
      if (t["user"].get(u)) std::abort();
      uids.push_back(uint64_t(u["id"]));
      dom::object rt;
      if (!t["retweeted_status"].get(rt)) uids.push_back(uint64_t(rt["user"]["id"]));
    }
    do_not_optimize(uids.size());
  });
  std::printf("Q4|distinct_user_id|count=%zu|raw=%zu|od=%6.2f|od_ptr=%6.2f|dom=%6.2f\n",
              distinct_cnt, uids.size(), g_duid_od, g_duid_ptr, g_duid_dom);

  // 4.2 top_tweet (max_retweet_count = 60, canonical simdjson benchmark)
  int64_t best_rt = -1;
  std::string best_sn, best_txt;
  auto run_top_tweet = [&]() {
    best_rt = -1;
    ondemand::value sn_v, txt_v;
    auto doc = od_p.iterate(tw.padded);
    for (auto t : doc["statuses"]) {
      auto t_txt = t["text"];
      auto t_sn = t["user"]["screen_name"];
      int64_t rt = t["retweet_count"];
      if (rt <= 60 && rt >= best_rt) {
        best_rt = rt;
        txt_v = std::move(t_txt);
        sn_v = std::move(t_sn);
      }
    }
    std::string_view s_sn = sn_v, s_txt = txt_v;
    best_sn.assign(s_sn);
    best_txt.assign(s_txt);
    do_not_optimize(best_rt);
  };
  double g_top_od = bench_gbps(tw.padded.size(), run_top_tweet);
  double g_top_dom = bench_gbps(tw.padded.size(), [&]() {
    int64_t br = -1;
    std::string_view sn, txt;
    dom::element doc;
    if (dom_p.parse(tw.padded).get(doc)) std::abort();
    for (dom::element t : doc["statuses"]) {
      int64_t rt = t["retweet_count"];
      if (rt <= 60 && rt >= br) {
        br = rt;
        sn = t["user"]["screen_name"];
        txt = t["text"];
      }
    }
    do_not_optimize(br);
    do_not_optimize(sn.size() + txt.size());
  });
  std::printf("Q4|top_tweet|rt=%lld|sn=%s|txt_fnv=%llu|od=%6.2f|dom=%6.2f\n",
              (long long)best_rt, best_sn.c_str(),
              (unsigned long long)fnv1a(best_txt.data(), best_txt.size()), g_top_od, g_top_dom);

  // 4.3 find_tweet (id = 505874901689851904)
  std::string found_txt;
  double g_find_od = bench_gbps(tw.padded.size(), [&]() {
    auto doc = od_p.iterate(tw.padded);
    for (auto t : doc.find_field("statuses")) {
      if (uint64_t(t.find_field("id")) == 505874901689851904ULL) {
        std::string_view sv = t.find_field("text");
        found_txt.assign(sv);
        break;
      }
    }
    do_not_optimize(found_txt.size());
  });
  double g_find_dom = bench_gbps(tw.padded.size(), [&]() {
    dom::element doc;
    if (dom_p.parse(tw.padded).get(doc)) std::abort();
    for (dom::element t : doc["statuses"]) {
      if (uint64_t(t["id"]) == 505874901689851904ULL) {
        std::string_view sv = t["text"];
        found_txt.assign(sv);
        break;
      }
    }
    do_not_optimize(found_txt.size());
  });
  std::printf("Q4|find_tweet|txt_fnv=%llu|od=%6.2f|dom=%6.2f\n",
              (unsigned long long)fnv1a(found_txt.data(), found_txt.size()), g_find_od, g_find_dom);

  // 4.4 partial_tweets
  uint64_t pt_sum = 0;
  size_t pt_cnt = 0;
  double g_pt_od = bench_gbps(tw.padded.size(), [&]() {
    uint64_t s = 0;
    size_t n_t = 0;
    auto doc = od_p.iterate(tw.padded);
    for (ondemand::object t : doc.find_field("statuses")) {
      std::string_view ca = t.find_field("created_at");
      uint64_t id = t.find_field("id");
      std::string_view txt = t.find_field("text");
      auto rep = t.find_field("in_reply_to_status_id");
      uint64_t rep_id = rep.is_null() ? 0 : uint64_t(rep);
      ondemand::object u = t.find_field("user");
      uint64_t uid = u.find_field("id");
      std::string_view sn = u.find_field("screen_name");
      uint64_t rtc = t.find_field("retweet_count");
      uint64_t fav = t.find_field("favorite_count");
      s += id + rep_id + uid + rtc + fav + ca.size() + txt.size() + sn.size();
      n_t++;
    }
    pt_sum = s;
    pt_cnt = n_t;
    do_not_optimize(s);
  });
  double g_pt_dom = bench_gbps(tw.padded.size(), [&]() {
    uint64_t s = 0;
    dom::element doc;
    if (dom_p.parse(tw.padded).get(doc)) std::abort();
    for (dom::object t : doc["statuses"]) {
      std::string_view ca = t["created_at"];
      uint64_t id = t["id"];
      std::string_view txt = t["text"];
      auto rep = t["in_reply_to_status_id"];
      uint64_t rep_id = rep.is_null() ? 0 : uint64_t(rep);
      dom::object u = t["user"];
      uint64_t uid = u["id"];
      std::string_view sn = u["screen_name"];
      uint64_t rtc = t["retweet_count"];
      uint64_t fav = t["favorite_count"];
      s += id + rep_id + uid + rtc + fav + ca.size() + txt.size() + sn.size();
    }
    do_not_optimize(s);
  });
  std::printf("Q4|partial_tweets|cnt=%zu|chk=%llu|od=%6.2f|dom=%6.2f\n",
              pt_cnt, (unsigned long long)pt_sum, g_pt_od, g_pt_dom);

  // 4.5 JSON Pointer lookup (twitter & citm)
  std::string ptr_tw, ptr_citm;
  double g_ptrtw_od = bench_gbps(tw.padded.size(), [&]() {
    auto doc = od_p.iterate(tw.padded);
    std::string_view sv = doc.at_pointer("/statuses/99/user/screen_name");
    ptr_tw.assign(sv);
    do_not_optimize(ptr_tw.size());
  });
  double g_ptrcitm_od = bench_gbps(citm.padded.size(), [&]() {
    auto doc = od_p.iterate(citm.padded);
    std::string_view sv = doc.at_pointer("/areaNames/205706005");
    ptr_citm.assign(sv);
    do_not_optimize(ptr_citm.size());
  });
  std::printf("Q4|at_pointer|tw_sn=%s|citm=%s|tw_od=%6.2f|citm_od=%6.2f\n",
              ptr_tw.c_str(), ptr_citm.c_str(), g_ptrtw_od, g_ptrcitm_od);

  // 4.6 canada coordinates sum
  double can_sum = 0.0;
  size_t can_pts = 0;
  double g_can_od = bench_gbps(can.padded.size(), [&]() {
    double s = 0.0;
    size_t pts = 0;
    auto doc = od_p.iterate(can.padded);
    for (auto feat : doc["features"]) {
      for (auto ring : feat["geometry"]["coordinates"]) {
        for (auto coord : ring) {
          auto it = coord.begin();
          double x = double(*it);
          ++it;
          double y = double(*it);
          s += x + y;
          pts++;
        }
      }
    }
    can_sum = s;
    can_pts = pts;
    do_not_optimize(s);
  });
  double g_can_dom = bench_gbps(can.padded.size(), [&]() {
    double s = 0.0;
    dom::element doc;
    if (dom_p.parse(can.padded).get(doc)) std::abort();
    for (dom::element feat : doc["features"]) {
      for (dom::element ring : feat["geometry"]["coordinates"]) {
        for (dom::element coord : ring) {
          auto it = coord.get_array().begin();
          double x = double(*it);
          ++it;
          double y = double(*it);
          s += x + y;
        }
      }
    }
    do_not_optimize(s);
  });
  std::printf("Q4|canada_coords|pts=%zu|sum=%.3f|od=%6.2f|dom=%6.2f\n",
              can_pts, can_sum, g_can_od, g_can_dom);

  // [SUITE 5] Multi-document NDJSON
  std::cout << "\n[SUITE 5] Multi-Document NDJSON (amazon_cellphones & 400k logs)\n";
  // 5A. official amazon_cellphones.ndjson scaled 100x (~27.7 MB)
  padded_string amz_one;
  if (padded_string::load(ex_dir + "/amazon_cellphones.ndjson").get(amz_one)) return 1;
  std::string amz_big;
  amz_big.reserve(amz_one.size() * 100 + 64);
  for (int i = 0; i < 100; ++i) amz_big.append(amz_one.data(), amz_one.size());
  padded_string amz_pad(amz_big);

  auto run_amz_od = [&](bool threaded) {
    od_p.threaded = threaded;
    std::unordered_map<std::string, std::pair<double, uint64_t>> mp;
    ondemand::document_stream stream;
    if (od_p.iterate_many(amz_pad).get(stream)) std::abort();
    for (auto doc : stream) {
      size_t idx = 0;
      std::string_view br;
      double rat = 0.0;
      uint64_t rev = 0;
      bool header = false;
      for (auto v : doc) {
        if (idx == 1) {
          br = std::string_view(v);
        } else if (idx == 5) {
          if (v.type() == ondemand::json_type::string) { header = true; break; }
          rat = double(v);
        } else if (idx == 7) {
          rev = uint64_t(v);
        }
        idx++;
      }
      if (!header) {
        auto& e = mp[std::string(br)];
        e.first += rat * double(rev);
        e.second += rev;
      }
    }
    do_not_optimize(mp.size());
    return mp;
  };
  auto amz_res = run_amz_od(false);
  uint64_t amz_tot_rev = 0;
  for (auto& kv : amz_res) amz_tot_rev += kv.second.second;
  double g_amz_od_1t = bench_gbps(amz_pad.size(), [&]() { run_amz_od(false); });
  double g_amz_od_2t_pipe = bench_gbps(amz_pad.size(), [&]() { run_amz_od(true); });
  double g_amz_dom_1t = bench_gbps(amz_pad.size(), [&]() {
    dom_p.threaded = false;
    std::unordered_map<std::string, std::pair<double, uint64_t>> mp;
    dom::document_stream stream;
    if (dom_p.parse_many(amz_pad).get(stream)) std::abort();
    for (dom::element doc : stream) {
      dom::array arr;
      if (doc.get(arr)) std::abort();
      auto it = arr.begin();
      ++it; std::string_view br = *it;
      ++it; ++it; ++it; ++it;
      if ((*it).is_string()) continue;
      double rat = *it;
      ++it; ++it;
      uint64_t rev = *it;
      auto& e = mp[std::string(br)];
      e.first += rat * double(rev);
      e.second += rev;
    }
    do_not_optimize(mp.size());
  });
  auto amz_chunks = split_ndjson_chunks(amz_pad.data(), amz_pad.size(), pool.size());
  auto run_amz_od_pool = [&]() {
    std::vector<std::unordered_map<std::string, std::pair<double, uint64_t>>*> locals(amz_chunks.size(), nullptr);
    pool.run([&](size_t tid, WorkerCtx& ctx) {
      if (tid >= amz_chunks.size()) return;
      ctx.amz_map.clear();
      auto [s, e] = amz_chunks[tid];
      padded_string_view pv(amz_pad.data() + s, e - s, (amz_pad.size() + simdjson::SIMDJSON_PADDING) - s);
      ondemand::document_stream stream;
      if (ctx.od.iterate_many(pv).get(stream)) std::abort();
      for (auto doc : stream) {
        size_t idx = 0;
        std::string_view br;
        double rat = 0.0;
        uint64_t rev = 0;
        bool header = false;
        for (auto v : doc) {
          if (idx == 1) {
            br = std::string_view(v);
          } else if (idx == 5) {
            if (v.type() == ondemand::json_type::string) { header = true; break; }
            rat = double(v);
          } else if (idx == 7) {
            rev = uint64_t(v);
          }
          idx++;
        }
        if (!header) {
          auto& ent = ctx.amz_map[std::string(br)];
          ent.first += rat * double(rev);
          ent.second += rev;
        }
      }
      locals[tid] = &ctx.amz_map;
    });
    std::unordered_map<std::string, std::pair<double, uint64_t>> merged;
    for (auto* lm : locals) {
      if (!lm) continue;
      for (const auto& kv : *lm) {
        auto& ent = merged[kv.first];
        ent.first += kv.second.first;
        ent.second += kv.second.second;
      }
    }
    return merged;
  };
  {
    auto m = run_amz_od_pool();
    uint64_t r = 0;
    for (const auto& kv : m) r += kv.second.second;
    if (m.size() != amz_res.size() || r != amz_tot_rev) std::abort();
  }
  double g_amz_od_pool_mt = bench_gbps(amz_pad.size(), [&]() {
    auto m = run_amz_od_pool();
    do_not_optimize(m.size());
  });
  auto run_amz_dom_pool = [&]() {
    std::vector<std::unordered_map<std::string, std::pair<double, uint64_t>>*> locals(amz_chunks.size(), nullptr);
    pool.run([&](size_t tid, WorkerCtx& ctx) {
      if (tid >= amz_chunks.size()) return;
      ctx.amz_map.clear();
      auto [s, e] = amz_chunks[tid];
      padded_string_view pv(amz_pad.data() + s, e - s, (amz_pad.size() + simdjson::SIMDJSON_PADDING) - s);
      dom::document_stream stream;
      if (ctx.dom.parse_many(pv).get(stream)) std::abort();
      for (dom::element doc : stream) {
        dom::array arr;
        if (doc.get(arr)) std::abort();
        auto it = arr.begin();
        ++it; std::string_view br = *it;
        ++it; ++it; ++it; ++it;
        if ((*it).is_string()) continue;
        double rat = *it;
        ++it; ++it;
        uint64_t rev = *it;
        auto& ent = ctx.amz_map[std::string(br)];
        ent.first += rat * double(rev);
        ent.second += rev;
      }
      locals[tid] = &ctx.amz_map;
    });
    std::unordered_map<std::string, std::pair<double, uint64_t>> merged;
    for (auto* lm : locals) {
      if (!lm) continue;
      for (const auto& kv : *lm) {
        auto& ent = merged[kv.first];
        ent.first += kv.second.first;
        ent.second += kv.second.second;
      }
    }
    return merged;
  };
  {
    auto m = run_amz_dom_pool();
    uint64_t r = 0;
    for (const auto& kv : m) r += kv.second.second;
    if (m.size() != amz_res.size() || r != amz_tot_rev) std::abort();
  }
  double g_amz_dom_pool_mt = bench_gbps(amz_pad.size(), [&]() {
    auto m = run_amz_dom_pool();
    do_not_optimize(m.size());
  });
  std::printf("N5|amazon_cellphones_100x|bytes=%zu|brands=%zu|rev=%llu|od_1t=%6.2f|od_2t_pipe=%6.2f|dom_1t=%6.2f|od_pool_mt=%6.2f|dom_pool_mt=%6.2f\n",
              amz_pad.size(), amz_res.size(), (unsigned long long)amz_tot_rev,
              g_amz_od_1t, g_amz_od_2t_pipe, g_amz_dom_1t, g_amz_od_pool_mt, g_amz_dom_pool_mt);

  // 5B. Structured 400k NDJSON log analytics (exact same corpus formula in C++ & Rust!)
  std::string nd400;
  nd400.reserve(400000 * 136);
  const char* regions[4] = {"us-east-1", "us-west-2", "eu-west-1", "ap-south-1"};
  const char* msgs[2] = {"healthy heartbeat tick", "disk timeout on nvme0"};
  for (uint64_t i = 0; i < 400000; ++i) {
    const char* status = (i % 200 == 42) ? "error" : "ok";
    const char* reg = regions[i % 4];
    uint64_t lat = ((i * 37ULL + 13ULL) % 10000ULL);
    const char* msg = (i % 100 == 7) ? msgs[1] : msgs[0];
    char line[256];
    int m = std::snprintf(line, sizeof(line),
                          "{\"id\":%llu,\"status\":\"%s\",\"region\":\"%s\",\"latency_us\":%llu,\"msg\":\"%s\"}\n",
                          (unsigned long long)i, status, reg, (unsigned long long)lat, msg);
    nd400.append(line, size_t(m));
  }
  padded_string nd_pad(nd400);
  uint64_t nd_fnv = fnv1a(nd400.data(), nd400.size());

  auto nd_chunks = split_ndjson_chunks(nd_pad.data(), nd_pad.size(), pool.size());

  // 5B-1: Full scan (SumI64 /latency_us across all 400k docs)
  int64_t sum_all = 0;
  double g_nd_all_1t = bench_gbps(nd_pad.size(), [&]() {
    od_p.threaded = false;
    int64_t s = 0;
    ondemand::document_stream stream;
    if (od_p.iterate_many(nd_pad).get(stream)) std::abort();
    for (auto doc : stream) s += int64_t(doc.find_field("latency_us"));
    sum_all = s;
    do_not_optimize(s);
  });
  double g_nd_all_2t_pipe = bench_gbps(nd_pad.size(), [&]() {
    od_p.threaded = true;
    int64_t s = 0;
    ondemand::document_stream stream;
    if (od_p.iterate_many(nd_pad).get(stream)) std::abort();
    for (auto doc : stream) s += int64_t(doc.find_field("latency_us"));
    do_not_optimize(s);
  });
  double g_nd_dom_1t = bench_gbps(nd_pad.size(), [&]() {
    dom_p.threaded = false;
    int64_t s = 0;
    dom::document_stream stream;
    if (dom_p.parse_many(nd_pad).get(stream)) std::abort();
    for (dom::element doc : stream) s += int64_t(doc["latency_us"]);
    do_not_optimize(s);
  });
  double g_nd_dom_2t_pipe = bench_gbps(nd_pad.size(), [&]() {
    dom_p.threaded = true;
    int64_t s = 0;
    dom::document_stream stream;
    if (dom_p.parse_many(nd_pad).get(stream)) std::abort();
    for (dom::element doc : stream) s += int64_t(doc["latency_us"]);
    do_not_optimize(s);
  });
  auto run_nd_all_pool = [&]() -> int64_t {
    std::vector<int64_t> sums(nd_chunks.size(), 0);
    pool.run([&](size_t tid, WorkerCtx& ctx) {
      if (tid >= nd_chunks.size()) return;
      auto [s, e] = nd_chunks[tid];
      padded_string_view pv(nd_pad.data() + s, e - s, (nd_pad.size() + simdjson::SIMDJSON_PADDING) - s);
      ondemand::document_stream st;
      if (ctx.od.iterate_many(pv).get(st)) std::abort();
      int64_t local_s = 0;
      for (auto doc : st) local_s += int64_t(doc.find_field("latency_us"));
      sums[tid] = local_s;
    });
    int64_t tot = 0;
    for (int64_t v : sums) tot += v;
    return tot;
  };
  if (run_nd_all_pool() != sum_all) std::abort();
  double g_nd_all_pool_mt = bench_gbps(nd_pad.size(), [&]() {
    int64_t tot = run_nd_all_pool();
    do_not_optimize(tot);
  });

  // 5B-2: Selective filter status=="error" (0.5%) -> CollectU64 /id
  size_t err_cnt = 0;
  uint64_t err_id_sum = 0;
  std::vector<uint64_t> out_ids;
  double g_nd_sel_1t = bench_gbps(nd_pad.size(), [&]() {
    od_p.threaded = false;
    out_ids.clear();
    ondemand::document_stream stream;
    if (od_p.iterate_many(nd_pad).get(stream)) std::abort();
    for (auto doc : stream) {
      uint64_t id = doc.find_field("id");
      std::string_view st = doc.find_field("status");
      if (st == "error") out_ids.push_back(id);
    }
    err_cnt = out_ids.size();
    do_not_optimize(out_ids.size());
  });
  err_id_sum = 0;
  for (uint64_t x : out_ids) err_id_sum += x;

  // Persistent worker pool with pre-allocated per-worker parsers (apples-to-apples vs WorkerPool!)
  auto run_nd_sel_pool = [&]() -> std::pair<size_t, uint64_t> {
    std::vector<std::vector<uint64_t>*> locals(nd_chunks.size(), nullptr);
    pool.run([&](size_t tid, WorkerCtx& ctx) {
      if (tid >= nd_chunks.size()) return;
      ctx.ids.clear();
      auto [s, e] = nd_chunks[tid];
      padded_string_view pv(nd_pad.data() + s, e - s, (nd_pad.size() + simdjson::SIMDJSON_PADDING) - s);
      ondemand::document_stream st;
      if (ctx.od.iterate_many(pv).get(st)) std::abort();
      for (auto doc : st) {
        uint64_t id = doc.find_field("id");
        std::string_view status = doc.find_field("status");
        if (status == "error") ctx.ids.push_back(id);
      }
      locals[tid] = &ctx.ids;
    });
    size_t tot_cnt = 0;
    uint64_t tot_sum = 0;
    for (auto* v : locals) {
      if (!v) continue;
      tot_cnt += v->size();
      for (uint64_t x : *v) tot_sum += x;
    }
    return {tot_cnt, tot_sum};
  };
  {
    auto [cnt, id_s] = run_nd_sel_pool();
    if (cnt != err_cnt || id_s != err_id_sum) std::abort();
  }
  double g_nd_sel_pool_mt = bench_gbps(nd_pad.size(), [&]() {
    auto [cnt, id_s] = run_nd_sel_pool();
    do_not_optimize(cnt);
    do_not_optimize(id_s);
  });

  // 5B-3: Selective status=="error" && latency_us > 5000 -> SumI64 /latency_us
  int64_t filt_sum = 0;
  double g_nd_agg_1t = bench_gbps(nd_pad.size(), [&]() {
    od_p.threaded = false;
    int64_t acc = 0;
    ondemand::document_stream stream;
    if (od_p.iterate_many(nd_pad).get(stream)) std::abort();
    for (auto doc : stream) {
      std::string_view st = doc.find_field("status");
      if (st == "error") {
        int64_t lat = doc.find_field("latency_us");
        if (lat > 5000) acc += lat;
      }
    }
    filt_sum = acc;
    do_not_optimize(acc);
  });
  auto run_nd_agg_pool = [&]() -> int64_t {
    std::vector<int64_t> sums(nd_chunks.size(), 0);
    pool.run([&](size_t tid, WorkerCtx& ctx) {
      if (tid >= nd_chunks.size()) return;
      auto [s, e] = nd_chunks[tid];
      padded_string_view pv(nd_pad.data() + s, e - s, (nd_pad.size() + simdjson::SIMDJSON_PADDING) - s);
      ondemand::document_stream st;
      if (ctx.od.iterate_many(pv).get(st)) std::abort();
      int64_t acc = 0;
      for (auto doc : st) {
        std::string_view status = doc.find_field("status");
        if (status == "error") {
          int64_t lat = doc.find_field("latency_us");
          if (lat > 5000) acc += lat;
        }
      }
      sums[tid] = acc;
    });
    int64_t tot = 0;
    for (int64_t v : sums) tot += v;
    return tot;
  };
  if (run_nd_agg_pool() != filt_sum) std::abort();
  double g_nd_agg_pool_mt = bench_gbps(nd_pad.size(), [&]() {
    int64_t tot = run_nd_agg_pool();
    do_not_optimize(tot);
  });

  std::printf("N5|ndjson_400k|bytes=%zu|fnv=%llu|sum_all=%lld|err_cnt=%zu|err_id_sum=%llu|filt_sum=%lld|all_1t=%6.2f|all_2t_pipe=%6.2f|dom_1t=%6.2f|dom_2t_pipe=%6.2f|all_pool_mt=%6.2f|sel_1t=%6.2f|sel_pool_mt=%6.2f|agg_1t=%6.2f|agg_pool_mt=%6.2f\n",
              nd400.size(), (unsigned long long)nd_fnv, (long long)sum_all, err_cnt,
              (unsigned long long)err_id_sum, (long long)filt_sum,
              g_nd_all_1t, g_nd_all_2t_pipe, g_nd_dom_1t, g_nd_dom_2t_pipe, g_nd_all_pool_mt,
              g_nd_sel_1t, g_nd_sel_pool_mt, g_nd_agg_1t, g_nd_agg_pool_mt);

  // 5B-4: Hybrid structured + substring predicate: status=="ok" && msg.contains("nvme0") -> SumI64 /latency_us
  size_t hyb_cnt = 0;
  int64_t hyb_sum = 0;
  double g_nd_hyb_1t = bench_gbps(nd_pad.size(), [&]() {
    od_p.threaded = false;
    size_t cnt = 0;
    int64_t acc = 0;
    ondemand::document_stream stream;
    if (od_p.iterate_many(nd_pad).get(stream)) std::abort();
    for (auto doc : stream) {
      std::string_view st = doc.find_field("status");
      int64_t lat = doc.find_field("latency_us");
      std::string_view msg = doc.find_field("msg");
      if (st == "ok" && msg.find("nvme0") != std::string_view::npos) {
        acc += lat;
        ++cnt;
      }
    }
    hyb_cnt = cnt;
    hyb_sum = acc;
    do_not_optimize(acc);
  });
  auto run_nd_hyb_pool = [&]() -> std::pair<size_t, int64_t> {
    std::vector<std::pair<size_t, int64_t>> parts(nd_chunks.size(), {0, 0});
    pool.run([&](size_t tid, WorkerCtx& ctx) {
      if (tid >= nd_chunks.size()) return;
      auto [s, e] = nd_chunks[tid];
      padded_string_view pv(nd_pad.data() + s, e - s, (nd_pad.size() + simdjson::SIMDJSON_PADDING) - s);
      ondemand::document_stream st;
      if (ctx.od.iterate_many(pv).get(st)) std::abort();
      size_t cnt = 0;
      int64_t acc = 0;
      for (auto doc : st) {
        std::string_view status = doc.find_field("status");
        int64_t lat = doc.find_field("latency_us");
        std::string_view msg = doc.find_field("msg");
        if (status == "ok" && msg.find("nvme0") != std::string_view::npos) {
          acc += lat;
          ++cnt;
        }
      }
      parts[tid] = {cnt, acc};
    });
    size_t tot_c = 0;
    int64_t tot_s = 0;
    for (auto [c, s] : parts) { tot_c += c; tot_s += s; }
    return {tot_c, tot_s};
  };
  {
    auto [hc, hs] = run_nd_hyb_pool();
    if (hc != hyb_cnt || hs != hyb_sum) std::abort();
  }
  double g_nd_hyb_pool_mt = bench_gbps(nd_pad.size(), [&]() {
    auto [hc, hs] = run_nd_hyb_pool();
    do_not_optimize(hc);
    do_not_optimize(hs);
  });
  std::printf("N5_HYBRID|ndjson_400k|hyb_cnt=%zu|hyb_sum=%lld|hyb_1t=%6.2f|hyb_pool_mt=%6.2f\n",
              hyb_cnt, (long long)hyb_sum, g_nd_hyb_1t, g_nd_hyb_pool_mt);

  return 0;
  } catch (const simdjson::simdjson_error& e) {
    std::cerr << "\nSIMDJSON_ERROR: " << e.what() << "\n";
    return 1;
  }
}
