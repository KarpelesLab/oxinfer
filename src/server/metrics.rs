//! Prometheus text exposition for the addressed server. Read the counters
//! directly so a scrape never scans the prompt cache or lists request bodies.
use super::{Api, ApiResponse};
use std::collections::BTreeMap;
use std::fmt::{Display, Write};

#[derive(Default)]
struct Metrics {
    // Prometheus requires a single TYPE line before each group of samples.
    families: BTreeMap<&'static str, String>,
}

impl Metrics {
    fn sample(&mut self, name: &'static str, labels: &str, value: impl Display) {
        let group = self.families.entry(name).or_default();
        writeln!(group, "oxinfer_{name}{labels} {value}").unwrap();
    }

    fn render(self) -> String {
        let mut text = String::new();
        for (name, group) in self.families {
            let ty = if name.ends_with("_total") { "counter" } else { "gauge" };
            writeln!(text, "# TYPE oxinfer_{name} {ty}").unwrap();
            text.push_str(&group);
        }
        text
    }
}

fn escape(value: &str) -> String {
    value.replace('\\', "\\\\").replace('\n', "\\n").replace('"', "\\\"")
}

pub(super) fn response(api: &Api) -> ApiResponse {
    let mut m = Metrics::default();
    let (served, cancelled) = api.activity.counters();
    m.sample("start_time_seconds", "", api.activity.started_unix);
    m.sample("requests_total", "", served);
    m.sample("cancelled_requests_total", "", cancelled);
    m.sample("requests_in_flight", "", api.activity.active_count());
    m.sample("generated_tokens_total", "", api.activity.tokens_total());
    if api.opts.response_store != 0 {
        let (entries, bytes) = api.responses.usage();
        m.sample("response_store_entries", "", entries);
        m.sample("response_store_bytes", "", bytes);
        m.sample("response_store_limit_bytes", "", api.opts.response_store);
    }
    for model in api.models.status() {
        let id = escape(&model.spec.id);
        let labels = format!("{{model=\"{id}\"}}");
        let mut model_sample = |name, value: u64| m.sample(name, &labels, value);
        model_sample("model_loaded", u64::from(model.loaded));
        model_sample("model_busy", u64::from(model.busy));
        model_sample("model_memory_bytes", model.bytes);
        model_sample("model_vram_bytes", model.vram);
        let Some(d) = model.details.filter(|_| model.loaded) else {
            continue;
        };
        if let Some(bytes) = d.checkpoint_bytes {
            model_sample("model_checkpoint_bytes", bytes);
        }
        if let Some(u) = d.prompt_usage {
            model_sample("prompt_inputs_total", u.inputs);
            model_sample("reused_prompt_inputs_total", u.reused_inputs);
            model_sample("prompt_tokens_total", u.tokens);
            model_sample("cached_prompt_tokens_total", u.cached_tokens);
            model_sample("restored_prompt_tokens_total", u.restored_tokens);
        }
        if let Some(group) = d.group.and_then(|w| w.upgrade()) {
            let st = group.stats();
            model_sample("decode_batches_total", st.batches);
            model_sample("decode_rows_total", st.rows);
            model_sample("prompt_batches_total", st.prompt_passes);
            model_sample("prompt_rows_total", st.prompt_runs);
            model_sample("shared_prompt_bytes", group.share().bytes() as u64);
        }
        if let Some(stream) = d.streamer.and_then(|w| w.upgrade()) {
            let st = stream.stats();
            model_sample("stream_read_bytes_total", st.bytes_read);
            model_sample("stream_stalls_total", st.stalls);
            model_sample("stream_parts_total", st.parts);
            model_sample("stream_cached_parts_total", st.parts_cached);
        }
        if let Some(store) = d.cold.and_then(|w| w.upgrade()) {
            let st = store.stats();
            model_sample("expert_host_cache_bytes", st.cached_bytes);
            model_sample("expert_device_cache_bytes", st.device.bytes);
            model_sample("expert_device_slots", st.device.slots);
            model_sample("expert_device_preloaded", st.device.preloaded);
            for (phase, traffic) in [
                ("prompt", st.prompt),
                ("decode", st.decode),
                ("prefetch", st.prefetch),
                ("preload", st.preload),
            ] {
                let by_phase = format!("{{model=\"{id}\",phase=\"{phase}\"}}");
                m.sample("expert_cache_hits_total", &by_phase, traffic.hits);
                m.sample("expert_cache_misses_total", &by_phase, traffic.misses);
                m.sample("expert_read_bytes_total", &by_phase, traffic.bytes_read);
            }
        }
        if let Some(u) = d.prompt_usage {
            m.sample("prompt_restore_seconds_total", &labels, u.restore_secs);
        }
        m.sample("model_load_seconds", &labels, d.load_secs);
    }
    ApiResponse::new(200, "text/plain; version=0.0.4; charset=utf-8", m.render().into_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escape_labels_and_group_metrics() {
        let mut m = Metrics::default();
        let label = format!("{{model=\"{}\"}}", escape("a\\b\"\nx"));
        m.sample("model_busy", &label, 0);
        m.sample("requests_total", "", u64::MAX);
        m.sample("model_busy", "{model=\"b\"}", 1);
        assert_eq!(
            m.render(),
            concat!(
                "# TYPE oxinfer_model_busy gauge\n",
                "oxinfer_model_busy{model=\"a\\\\b\\\"\\nx\"} 0\n",
                "oxinfer_model_busy{model=\"b\"} 1\n",
                "# TYPE oxinfer_requests_total counter\n",
                "oxinfer_requests_total 18446744073709551615\n",
            )
        );
    }
}
