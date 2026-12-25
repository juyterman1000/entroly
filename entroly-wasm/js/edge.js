// Generated from pkg/entroly_wasm.js by scripts/build_edge_glue.js; do not edit manually.

function normalizeWasmModule(wasmSource) {
  if (wasmSource instanceof WebAssembly.Module) {
    return wasmSource;
  }
  if (wasmSource instanceof ArrayBuffer || ArrayBuffer.isView(wasmSource)) {
    return new WebAssembly.Module(wasmSource);
  }
  throw new TypeError(
    'Expected a WebAssembly.Module, ArrayBuffer, or TypedArray of WASM bytes.'
  );
}

function bindExportsFromInstance(exportsObj, getMemory) {
  return {
    ...exportsObj,
    EntrolyEngine: exportsObj.WasmEntrolyEngine,
    qccrSelect(fragments, query, budgetTokens = 4096, overrides = {}, preferred = []) {
      const payload = typeof fragments === 'string' ? fragments : JSON.stringify(fragments);
      const overridesJson = typeof overrides === 'string' ? overrides : JSON.stringify(overrides || {});
      const preferredJson = typeof preferred === 'string' ? preferred : JSON.stringify(preferred || []);
      const selected = JSON.parse(
        exportsObj.qccr_select(
          payload,
          budgetTokens >>> 0,
          String(query || ''),
          overridesJson,
          preferredJson
        )
      );
      return Array.isArray(selected) ? { selected, selected_count: selected.length } : selected;
    },
    memoryBytes() {
      return getMemory().buffer.byteLength;
    },
  };
}

function instantiateWithResolver(instantiateFn) {
  const exports = {};
  let wasm;
/* @ts-self-types="./entroly_wasm.d.ts" */

class WasmCognitiveBus {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmCognitiveBusFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmcognitivebus_free(ptr, 0);
    }
    /**
     * Full event shape: `id`, `source_agent`, `event_type`, `content`,
     * `timestamp`, `emotional_tag`, `salience`, `is_spike`.
     * @param {string} agent_id
     * @param {number | null} [limit]
     * @returns {string}
     */
    drainJSON(agent_id, limit) {
        let deferred3_0;
        let deferred3_1;
        try {
            const ptr0 = passStringToWasm0(agent_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len0 = WASM_VECTOR_LEN;
            const ret = wasm.wasmcognitivebus_drainJSON(this.__wbg_ptr, ptr0, len0, isLikeNone(limit) ? 0x100000001 : (limit) >>> 0);
            var ptr2 = ret[0];
            var len2 = ret[1];
            if (ret[3]) {
                ptr2 = 0; len2 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred3_0 = ptr2;
            deferred3_1 = len2;
            return getStringFromWasm0(ptr2, len2);
        } finally {
            wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
        }
    }
    /**
     * Hippocampus bridge shape: `content`, `source`, `salience`,
     * `emotional_tag`, `event_type`. Deliberately narrower than `drainJSON`.
     * @returns {string}
     */
    drainMemoryBridgeJSON() {
        let deferred2_0;
        let deferred2_1;
        try {
            const ret = wasm.wasmcognitivebus_drainMemoryBridgeJSON(this.__wbg_ptr);
            var ptr1 = ret[0];
            var len1 = ret[1];
            if (ret[3]) {
                ptr1 = 0; len1 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred2_0 = ptr1;
            deferred2_1 = len1;
            return getStringFromWasm0(ptr1, len1);
        } finally {
            wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
        }
    }
    /**
     * `memorySalienceThreshold` matches the PyO3 default of 50.0.
     * @param {number | null} [memory_salience_threshold]
     */
    constructor(memory_salience_threshold) {
        const ret = wasm.wasmcognitivebus_new(!isLikeNone(memory_salience_threshold), isLikeNone(memory_salience_threshold) ? 0 : memory_salience_threshold);
        this.__wbg_ptr = ret >>> 0;
        WasmCognitiveBusFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Returns the number of subscribers the event was routed to, exactly as
     * the PyO3 `publish` does.
     * @param {string} source_agent
     * @param {string} event_type
     * @param {string} content
     * @param {number | null} [emotional_tag]
     * @param {number | null} [salience]
     * @returns {number}
     */
    publish(source_agent, event_type, content, emotional_tag, salience) {
        const ptr0 = passStringToWasm0(source_agent, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(event_type, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passStringToWasm0(content, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len2 = WASM_VECTOR_LEN;
        const ret = wasm.wasmcognitivebus_publish(this.__wbg_ptr, ptr0, len0, ptr1, len1, ptr2, len2, isLikeNone(emotional_tag) ? 0xFFFFFF : emotional_tag, !isLikeNone(salience), isLikeNone(salience) ? 0 : salience);
        return ret >>> 0;
    }
    /**
     * @param {string} agent_id
     * @returns {number}
     */
    queueDepth(agent_id) {
        const ptr0 = passStringToWasm0(agent_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmcognitivebus_queueDepth(this.__wbg_ptr, ptr0, len0);
        return ret >>> 0;
    }
    /**
     * @param {string} agent_id
     * @param {string} task_text
     */
    setTaskContext(agent_id, task_text) {
        const ptr0 = passStringToWasm0(agent_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(task_text, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        wasm.wasmcognitivebus_setTaskContext(this.__wbg_ptr, ptr0, len0, ptr1, len1);
    }
    /**
     * @param {number} tick
     */
    setTick(tick) {
        wasm.wasmcognitivebus_setTick(this.__wbg_ptr, tick);
    }
    /**
     * @returns {string}
     */
    statsJSON() {
        let deferred2_0;
        let deferred2_1;
        try {
            const ret = wasm.wasmcognitivebus_statsJSON(this.__wbg_ptr);
            var ptr1 = ret[0];
            var len1 = ret[1];
            if (ret[3]) {
                ptr1 = 0; len1 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred2_0 = ptr1;
            deferred2_1 = len1;
            return getStringFromWasm0(ptr1, len1);
        } finally {
            wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
        }
    }
    /**
     * `eventTypesJSON` is a JSON array of event-type strings. Passing them as
     * JSON rather than a `Box<[JsString]>` keeps one decoding path shared with
     * every other binding here.
     * @param {string} agent_id
     * @param {string} event_types_json
     */
    subscribe(agent_id, event_types_json) {
        const ptr0 = passStringToWasm0(agent_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(event_types_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ret = wasm.wasmcognitivebus_subscribe(this.__wbg_ptr, ptr0, len0, ptr1, len1);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    tick() {
        wasm.wasmcognitivebus_tick(this.__wbg_ptr);
    }
    /**
     * @param {string} agent_id
     */
    unsubscribe(agent_id) {
        const ptr0 = passStringToWasm0(agent_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.wasmcognitivebus_unsubscribe(this.__wbg_ptr, ptr0, len0);
    }
}
if (Symbol.dispose) WasmCognitiveBus.prototype[Symbol.dispose] = WasmCognitiveBus.prototype.free;
exports.WasmCognitiveBus = WasmCognitiveBus;

class WasmEntrolyEngine {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmEntrolyEngineFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmentrolyengine_free(ptr, 0);
    }
    /**
     * Advance the turn counter and apply Ebbinghaus decay.
     */
    advance_turn() {
        wasm.wasmentrolyengine_advance_turn(this.__wbg_ptr);
    }
    /**
     * Analyze codebase health (A-F grade).
     * @returns {any}
     */
    analyze_health() {
        const ret = wasm.wasmentrolyengine_analyze_health(this.__wbg_ptr);
        return ret;
    }
    /**
     * Clear EGSC cache.
     */
    cache_clear() {
        wasm.wasmentrolyengine_cache_clear(this.__wbg_ptr);
    }
    /**
     * Cache hit rate.
     * @returns {number}
     */
    cache_hit_rate() {
        const ret = wasm.wasmentrolyengine_cache_hit_rate(this.__wbg_ptr);
        return ret;
    }
    /**
     * Cache empty check.
     * @returns {boolean}
     */
    cache_is_empty() {
        const ret = wasm.wasmentrolyengine_cache_is_empty(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * Cache entry count.
     * @returns {number}
     */
    cache_len() {
        const ret = wasm.wasmentrolyengine_cache_len(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Classify a task query.
     * @param {string} query
     * @returns {any}
     */
    classify_task(query) {
        const ptr0 = passStringToWasm0(query, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmentrolyengine_classify_task(this.__wbg_ptr, ptr0, len0);
        return ret;
    }
    /**
     * Clear all fragments and reset engine.
     */
    clear() {
        wasm.wasmentrolyengine_clear(this.__wbg_ptr);
    }
    /**
     * Dependency graph stats.
     * @returns {any}
     */
    dep_graph_stats() {
        const ret = wasm.wasmentrolyengine_dep_graph_stats(this.__wbg_ptr);
        return ret;
    }
    /**
     * Verify and suppress hallucinations in LLM output.
     *
     * Modes:
     *   - "audit": no output change, certificates only (for dashboards)
     *   - "annotate": append warning footer listing unverified claims
     *   - "strict": supported→PASS, abstain→HEDGE [unverified], hallucinated→SUPPRESS
     *
     * Returns a JSON object with:
     *   - rewritten_output: the (possibly modified) response text
     *   - n_claims, n_supported, n_abstained, n_hallucinated
     *   - suppressed_count, warned_count, hallucination_rate
     *   - certificates: per-claim verification results
     *   - latency_ms
     * @param {string} context
     * @param {string} output
     * @param {string} profile
     * @param {string} mode
     * @returns {any}
     */
    eicv_suppress(context, output, profile, mode) {
        const ptr0 = passStringToWasm0(context, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(output, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passStringToWasm0(profile, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len2 = WASM_VECTOR_LEN;
        const ptr3 = passStringToWasm0(mode, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len3 = WASM_VECTOR_LEN;
        const ret = wasm.wasmentrolyengine_eicv_suppress(this.__wbg_ptr, ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3);
        return ret;
    }
    /**
     * Verify a single claim against evidence using the EICV pipeline.
     *
     * Returns a JSON object with:
     *   - phi: epistemic support density [0=hallucinated, 1=grounded]
     *   - hallucination_score: 1 - phi
     *   - decision: "supported" | "abstain" | "hallucinated"
     *   - layer_scores: per-layer breakdown (tg, nli, rnr, gamma, h_sem)
     *   - n_claim_atoms, n_ev_atoms, unsupported_fraction, contradiction_fraction
     *   - elapsed_ms
     *
     * Profiles: "rag" (default), "qa", "summarization", "dialogue", "fact_check"
     * @param {string} evidence
     * @param {string} claim
     * @param {string} profile
     * @returns {any}
     */
    eicv_verify(evidence, claim, profile) {
        const ptr0 = passStringToWasm0(evidence, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(claim, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passStringToWasm0(profile, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len2 = WASM_VECTOR_LEN;
        const ret = wasm.wasmentrolyengine_eicv_verify(this.__wbg_ptr, ptr0, len0, ptr1, len1, ptr2, len2);
        return ret;
    }
    /**
     * Detect entropy anomalies.
     * @returns {any}
     */
    entropy_anomalies() {
        const ret = wasm.wasmentrolyengine_entropy_anomalies(this.__wbg_ptr);
        return ret;
    }
    /**
     * Explain why each fragment was selected/excluded in last optimization.
     * @returns {any}
     */
    explain_selection() {
        const ret = wasm.wasmentrolyengine_explain_selection(this.__wbg_ptr);
        return ret;
    }
    /**
     * Export all fragments as JSON.
     * @returns {any}
     */
    export_fragments() {
        const ret = wasm.wasmentrolyengine_export_fragments(this.__wbg_ptr);
        return ret;
    }
    /**
     * Export full engine state as JSON string.
     * @returns {any}
     */
    export_state() {
        const ret = wasm.wasmentrolyengine_export_state(this.__wbg_ptr);
        return ret;
    }
    /**
     * Get fragment count.
     * @returns {number}
     */
    fragment_count() {
        const ret = wasm.wasmentrolyengine_fragment_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Get the current turn number.
     * @returns {number}
     */
    get_turn() {
        const ret = wasm.wasmentrolyengine_get_turn(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Hierarchical context compression.
     * @param {number} token_budget
     * @param {string} query
     * @returns {any}
     */
    hierarchical_compress(token_budget, query) {
        const ptr0 = passStringToWasm0(query, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmentrolyengine_hierarchical_compress(this.__wbg_ptr, token_budget, ptr0, len0);
        return ret;
    }
    /**
     * Import engine state from JSON string.
     * @param {string} json_str
     * @returns {any}
     */
    import_state(json_str) {
        const ptr0 = passStringToWasm0(json_str, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmentrolyengine_import_state(this.__wbg_ptr, ptr0, len0);
        return ret;
    }
    /**
     * Ingest a context fragment into the engine.
     * Pipeline: tokens → SimHash → dedup → entropy → criticality → depgraph → store
     * @param {string} content
     * @param {string} source
     * @param {number} token_count
     * @param {boolean} is_pinned
     * @returns {any}
     */
    ingest(content, source, token_count, is_pinned) {
        const ptr0 = passStringToWasm0(content, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(source, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ret = wasm.wasmentrolyengine_ingest(this.__wbg_ptr, ptr0, len0, ptr1, len1, token_count, is_pinned);
        return ret;
    }
    /**
     * Create a new Entroly engine with default parameters.
     */
    constructor() {
        const ret = wasm.wasmentrolyengine_new();
        this.__wbg_ptr = ret >>> 0;
        WasmEntrolyEngineFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Full optimization pipeline: IOS + PRISM + Channel Coding + Resonance + Causal.
     * @param {number} token_budget
     * @param {string} query
     * @returns {any}
     */
    optimize(token_budget, query) {
        const ptr0 = passStringToWasm0(query, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmentrolyengine_optimize(this.__wbg_ptr, token_budget, ptr0, len0);
        return ret;
    }
    /**
     * Query manifold stats.
     * @returns {any}
     */
    query_manifold_stats() {
        const ret = wasm.wasmentrolyengine_query_manifold_stats(this.__wbg_ptr);
        return ret;
    }
    /**
     * Semantic recall of relevant fragments.
     * @param {string} query
     * @param {number} top_k
     * @returns {any}
     */
    recall(query, top_k) {
        const ptr0 = passStringToWasm0(query, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmentrolyengine_recall(this.__wbg_ptr, ptr0, len0, top_k);
        return ret;
    }
    /**
     * AUTO retrieval — zero-config: relevance recall is *always* a
     * relevance need, so route to BM25, never the SimHash `recall()`.
     * Mirrors entroly-core's `recall_auto` exactly so every surface
     * (pip / Python-MCP / npm-wasm) ships ONE behaviour.
     * @param {string} query
     * @param {number} top_k
     * @returns {any}
     */
    recall_auto(query, top_k) {
        const ptr0 = passStringToWasm0(query, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmentrolyengine_recall_auto(this.__wbg_ptr, ptr0, len0, top_k);
        return ret;
    }
    /**
     * BM25 relevance retrieval — byte-identical behaviour to
     * entroly-core's `recall_bm25` (same ported `bm25.rs`, same schema
     * incl. the auditable score breakdown). This is the npm/wasm half
     * of the cross-runtime parity fix: SimHash `recall()` is a
     * near-duplicate metric (~0.44 R@1); a real BM25 is the correct
     * tool (~1.0). pip / Python-MCP / npm now behave the same.
     * @param {string} query
     * @param {number} top_k
     * @returns {any}
     */
    recall_bm25(query, top_k) {
        const ptr0 = passStringToWasm0(query, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmentrolyengine_recall_bm25(this.__wbg_ptr, ptr0, len0, top_k);
        return ret;
    }
    /**
     * Record failed outcome for specific fragment IDs.
     * @param {string} fragment_ids_json
     */
    record_failure(fragment_ids_json) {
        const ptr0 = passStringToWasm0(fragment_ids_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.wasmentrolyengine_record_failure(this.__wbg_ptr, ptr0, len0);
    }
    /**
     * Record a continuous reward signal.
     * @param {string} fragment_ids_json
     * @param {number} reward
     */
    record_reward(fragment_ids_json, reward) {
        const ptr0 = passStringToWasm0(fragment_ids_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.wasmentrolyengine_record_reward(this.__wbg_ptr, ptr0, len0, reward);
    }
    /**
     * Record successful outcome for specific fragment IDs.
     * @param {string} fragment_ids_json
     */
    record_success(fragment_ids_json) {
        const ptr0 = passStringToWasm0(fragment_ids_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.wasmentrolyengine_record_success(this.__wbg_ptr, ptr0, len0);
    }
    /**
     * Remove a fragment by ID.
     * @param {string} fragment_id
     * @returns {boolean}
     */
    remove(fragment_id) {
        const ptr0 = passStringToWasm0(fragment_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmentrolyengine_remove(this.__wbg_ptr, ptr0, len0);
        return ret !== 0;
    }
    /**
     * Scan a fragment for security vulnerabilities.
     * @param {string} fragment_id
     * @returns {any}
     */
    scan_fragment(fragment_id) {
        const ptr0 = passStringToWasm0(fragment_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmentrolyengine_scan_fragment(this.__wbg_ptr, ptr0, len0);
        return ret;
    }
    /**
     * Score context utilization from LLM response.
     * @param {string} response
     * @returns {any}
     */
    score_utilization(response) {
        const ptr0 = passStringToWasm0(response, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmentrolyengine_score_utilization(this.__wbg_ptr, ptr0, len0);
        return ret;
    }
    /**
     * Security report for all fragments.
     * @returns {any}
     */
    security_report() {
        const ret = wasm.wasmentrolyengine_security_report(this.__wbg_ptr);
        return ret;
    }
    /**
     * Semantic dedup report.
     * @returns {any}
     */
    semantic_dedup_report() {
        const ret = wasm.wasmentrolyengine_semantic_dedup_report(this.__wbg_ptr);
        return ret;
    }
    /**
     * Set cost-per-token directly.
     * @param {number} cost
     */
    set_cache_cost_per_token(cost) {
        wasm.wasmentrolyengine_set_cache_cost_per_token(this.__wbg_ptr, cost);
    }
    /**
     * Enable/disable channel coding.
     * @param {boolean} enabled
     */
    set_channel_coding_enabled(enabled) {
        wasm.wasmentrolyengine_set_channel_coding_enabled(this.__wbg_ptr, enabled);
    }
    /**
     * Set exploration rate.
     * @param {number} rate
     */
    set_exploration_rate(rate) {
        wasm.wasmentrolyengine_set_exploration_rate(this.__wbg_ptr, rate);
    }
    /**
     * Set cost model from model name.
     * @param {string} model_name
     */
    set_model(model_name) {
        const ptr0 = passStringToWasm0(model_name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.wasmentrolyengine_set_model(this.__wbg_ptr, ptr0, len0);
    }
    /**
     * Enable/disable query personas.
     * @param {boolean} enabled
     */
    set_query_personas_enabled(enabled) {
        wasm.wasmentrolyengine_set_query_personas_enabled(this.__wbg_ptr, enabled);
    }
    /**
     * Set scoring weights (normalized to sum=1.0).
     * @param {number} w_recency
     * @param {number} w_frequency
     * @param {number} w_semantic
     * @param {number} w_entropy
     */
    set_weights(w_recency, w_frequency, w_semantic, w_entropy) {
        wasm.wasmentrolyengine_set_weights(this.__wbg_ptr, w_recency, w_frequency, w_semantic, w_entropy);
    }
    /**
     * Get full engine statistics as JSON.
     * @returns {any}
     */
    stats() {
        const ret = wasm.wasmentrolyengine_stats(this.__wbg_ptr);
        return ret;
    }
}
if (Symbol.dispose) WasmEntrolyEngine.prototype[Symbol.dispose] = WasmEntrolyEngine.prototype.free;
exports.WasmEntrolyEngine = WasmEntrolyEngine;

class WasmNkbeAllocator {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmNkbeAllocatorFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmnkbeallocator_free(ptr, 0);
    }
    /**
     * Returns false when the agent is unknown, matching PyO3.
     * @param {string} agent_name
     * @param {string} fragment_id
     * @param {number} relevance
     * @param {number} token_cost
     * @returns {boolean}
     */
    addFragment(agent_name, fragment_id, relevance, token_cost) {
        const ptr0 = passStringToWasm0(agent_name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(fragment_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ret = wasm.wasmnkbeallocator_addFragment(this.__wbg_ptr, ptr0, len0, ptr1, len1, relevance, token_cost);
        return ret !== 0;
    }
    /**
     * `{agent_name: {budget, weight, utility}}`, as the engine builds it.
     * @returns {string}
     */
    allocateJSON() {
        let deferred2_0;
        let deferred2_1;
        try {
            const ret = wasm.wasmnkbeallocator_allocateJSON(this.__wbg_ptr);
            var ptr1 = ret[0];
            var len1 = ret[1];
            if (ret[3]) {
                ptr1 = 0; len1 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred2_0 = ptr1;
            deferred2_1 = len1;
            return getStringFromWasm0(ptr1, len1);
        } finally {
            wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
        }
    }
    /**
     * Defaults mirror the PyO3 constructor exactly: 128000 / 0.1 / 1e-4 / 30 /
     * 5 / 0.01. Divergent defaults would be a parity break that no test on
     * either side would notice.
     * @param {number | null} [global_budget]
     * @param {number | null} [tau]
     * @param {number | null} [epsilon]
     * @param {number | null} [max_iter]
     * @param {number | null} [nash_iterations]
     * @param {number | null} [learning_rate]
     */
    constructor(global_budget, tau, epsilon, max_iter, nash_iterations, learning_rate) {
        const ret = wasm.wasmnkbeallocator_new(isLikeNone(global_budget) ? 0x100000001 : (global_budget) >>> 0, !isLikeNone(tau), isLikeNone(tau) ? 0 : tau, !isLikeNone(epsilon), isLikeNone(epsilon) ? 0 : epsilon, isLikeNone(max_iter) ? 0x100000001 : (max_iter) >>> 0, isLikeNone(nash_iterations) ? 0x100000001 : (nash_iterations) >>> 0, !isLikeNone(learning_rate), isLikeNone(learning_rate) ? 0 : learning_rate);
        this.__wbg_ptr = ret >>> 0;
        WasmNkbeAllocatorFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * @param {string} name
     * @param {number} weight
     * @param {number} min_budget
     */
    registerAgent(name, weight, min_budget) {
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.wasmnkbeallocator_registerAgent(this.__wbg_ptr, ptr0, len0, weight, min_budget);
    }
    /**
     * @param {string} outcomes_json
     * @returns {boolean}
     */
    reinforce(outcomes_json) {
        const ptr0 = passStringToWasm0(outcomes_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmnkbeallocator_reinforce(this.__wbg_ptr, ptr0, len0);
        return ret !== 0;
    }
    /**
     * @returns {string}
     */
    statsJSON() {
        let deferred2_0;
        let deferred2_1;
        try {
            const ret = wasm.wasmnkbeallocator_statsJSON(this.__wbg_ptr);
            var ptr1 = ret[0];
            var len1 = ret[1];
            if (ret[3]) {
                ptr1 = 0; len1 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred2_0 = ptr1;
            deferred2_1 = len1;
            return getStringFromWasm0(ptr1, len1);
        } finally {
            wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
        }
    }
}
if (Symbol.dispose) WasmNkbeAllocator.prototype[Symbol.dispose] = WasmNkbeAllocator.prototype.free;
exports.WasmNkbeAllocator = WasmNkbeAllocator;

class WasmTrustEngine {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmTrustEngineFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmtrustengine_free(ptr, 0);
    }
    /**
     * @param {string} evidence
     * @param {string} claim
     * @returns {string}
     */
    assessClaimJSON(evidence, claim) {
        let deferred4_0;
        let deferred4_1;
        try {
            const ptr0 = passStringToWasm0(evidence, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len0 = WASM_VECTOR_LEN;
            const ptr1 = passStringToWasm0(claim, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            const ret = wasm.wasmtrustengine_assessClaimJSON(this.__wbg_ptr, ptr0, len0, ptr1, len1);
            var ptr3 = ret[0];
            var len3 = ret[1];
            if (ret[3]) {
                ptr3 = 0; len3 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred4_0 = ptr3;
            deferred4_1 = len3;
            return getStringFromWasm0(ptr3, len3);
        } finally {
            wasm.__wbindgen_free(deferred4_0, deferred4_1, 1);
        }
    }
    /**
     * @param {string} path
     * @returns {string}
     */
    fileCriticality(path) {
        let deferred2_0;
        let deferred2_1;
        try {
            const ptr0 = passStringToWasm0(path, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len0 = WASM_VECTOR_LEN;
            const ret = wasm.wasmtrustengine_fileCriticality(this.__wbg_ptr, ptr0, len0);
            deferred2_0 = ret[0];
            deferred2_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
        }
    }
    /**
     * @param {string} content
     * @returns {boolean}
     */
    hasSafetySignal(content) {
        const ptr0 = passStringToWasm0(content, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmtrustengine_hasSafetySignal(this.__wbg_ptr, ptr0, len0);
        return ret !== 0;
    }
    /**
     * @param {string} profile
     */
    constructor(profile) {
        const ptr0 = passStringToWasm0(profile, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmtrustengine_new(ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0] >>> 0;
        WasmTrustEngineFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
}
if (Symbol.dispose) WasmTrustEngine.prototype[Symbol.dispose] = WasmTrustEngine.prototype.free;
exports.WasmTrustEngine = WasmTrustEngine;

class WasmWorkGraph {
    static __wrap(ptr) {
        ptr = ptr >>> 0;
        const obj = Object.create(WasmWorkGraph.prototype);
        obj.__wbg_ptr = ptr;
        WasmWorkGraphFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmWorkGraphFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmworkgraph_free(ptr, 0);
    }
    /**
     * @param {string} json_text
     * @returns {string}
     */
    applyEventJSON(json_text) {
        let deferred3_0;
        let deferred3_1;
        try {
            const ptr0 = passStringToWasm0(json_text, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len0 = WASM_VECTOR_LEN;
            const ret = wasm.wasmworkgraph_applyEventJSON(this.__wbg_ptr, ptr0, len0);
            var ptr2 = ret[0];
            var len2 = ret[1];
            if (ret[3]) {
                ptr2 = 0; len2 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred3_0 = ptr2;
            deferred3_1 = len2;
            return getStringFromWasm0(ptr2, len2);
        } finally {
            wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
        }
    }
    /**
     * @param {string | null | undefined} workstream_id
     * @param {number} max_evidence
     * @param {boolean} pretty
     * @returns {string}
     */
    contextScopeJSON(workstream_id, max_evidence, pretty) {
        let deferred3_0;
        let deferred3_1;
        try {
            var ptr0 = isLikeNone(workstream_id) ? 0 : passStringToWasm0(workstream_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len0 = WASM_VECTOR_LEN;
            const ret = wasm.wasmworkgraph_contextScopeJSON(this.__wbg_ptr, ptr0, len0, max_evidence, pretty);
            var ptr2 = ret[0];
            var len2 = ret[1];
            if (ret[3]) {
                ptr2 = 0; len2 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred3_0 = ptr2;
            deferred3_1 = len2;
            return getStringFromWasm0(ptr2, len2);
        } finally {
            wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
        }
    }
    /**
     * @param {string} handoff_json
     * @param {string} manifest_json
     * @returns {string}
     */
    continuationProofJSON(handoff_json, manifest_json) {
        let deferred4_0;
        let deferred4_1;
        try {
            const ptr0 = passStringToWasm0(handoff_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len0 = WASM_VECTOR_LEN;
            const ptr1 = passStringToWasm0(manifest_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            const ret = wasm.wasmworkgraph_continuationProofJSON(this.__wbg_ptr, ptr0, len0, ptr1, len1);
            var ptr3 = ret[0];
            var len3 = ret[1];
            if (ret[3]) {
                ptr3 = 0; len3 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred4_0 = ptr3;
            deferred4_1 = len3;
            return getStringFromWasm0(ptr3, len3);
        } finally {
            wasm.__wbindgen_free(deferred4_0, deferred4_1, 1);
        }
    }
    /**
     * @param {number} now_ms
     * @param {boolean} pretty
     * @returns {string}
     */
    coordinationJSON(now_ms, pretty) {
        let deferred2_0;
        let deferred2_1;
        try {
            const ret = wasm.wasmworkgraph_coordinationJSON(this.__wbg_ptr, now_ms, pretty);
            var ptr1 = ret[0];
            var len1 = ret[1];
            if (ret[3]) {
                ptr1 = 0; len1 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred2_0 = ptr1;
            deferred2_1 = len1;
            return getStringFromWasm0(ptr1, len1);
        } finally {
            wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
        }
    }
    /**
     * @returns {number}
     */
    get eventCount() {
        const ret = wasm.wasmworkgraph_eventCount(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @param {boolean} pretty
     * @returns {string}
     */
    exportJSON(pretty) {
        let deferred2_0;
        let deferred2_1;
        try {
            const ret = wasm.wasmworkgraph_exportJSON(this.__wbg_ptr, pretty);
            var ptr1 = ret[0];
            var len1 = ret[1];
            if (ret[3]) {
                ptr1 = 0; len1 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred2_0 = ptr1;
            deferred2_1 = len1;
            return getStringFromWasm0(ptr1, len1);
        } finally {
            wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
        }
    }
    /**
     * @param {string} json_text
     * @returns {WasmWorkGraph}
     */
    static fromJSON(json_text) {
        const ptr0 = passStringToWasm0(json_text, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmworkgraph_fromJSON(ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return WasmWorkGraph.__wrap(ret[0]);
    }
    /**
     * @returns {string}
     */
    get graphCommitment() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.wasmworkgraph_graphCommitment(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * @param {string} workstream_id
     * @param {string} from_agent
     * @param {string} to_agent
     * @param {number} generated_at_ms
     * @param {boolean} pretty
     * @returns {string}
     */
    handoffJSON(workstream_id, from_agent, to_agent, generated_at_ms, pretty) {
        let deferred5_0;
        let deferred5_1;
        try {
            const ptr0 = passStringToWasm0(workstream_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len0 = WASM_VECTOR_LEN;
            const ptr1 = passStringToWasm0(from_agent, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            const ptr2 = passStringToWasm0(to_agent, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len2 = WASM_VECTOR_LEN;
            const ret = wasm.wasmworkgraph_handoffJSON(this.__wbg_ptr, ptr0, len0, ptr1, len1, ptr2, len2, generated_at_ms, pretty);
            var ptr4 = ret[0];
            var len4 = ret[1];
            if (ret[3]) {
                ptr4 = 0; len4 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred5_0 = ptr4;
            deferred5_1 = len4;
            return getStringFromWasm0(ptr4, len4);
        } finally {
            wasm.__wbindgen_free(deferred5_0, deferred5_1, 1);
        }
    }
    /**
     * @param {string} json_text
     * @returns {number}
     */
    mergeJSON(json_text) {
        const ptr0 = passStringToWasm0(json_text, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmworkgraph_mergeJSON(this.__wbg_ptr, ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] >>> 0;
    }
    /**
     * @param {string} repo_id
     */
    constructor(repo_id) {
        const ptr0 = passStringToWasm0(repo_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmworkgraph_new(ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0] >>> 0;
        WasmWorkGraphFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * @param {string} json_text
     * @returns {string}
     */
    observeRepositoryJSON(json_text) {
        let deferred3_0;
        let deferred3_1;
        try {
            const ptr0 = passStringToWasm0(json_text, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len0 = WASM_VECTOR_LEN;
            const ret = wasm.wasmworkgraph_observeRepositoryJSON(this.__wbg_ptr, ptr0, len0);
            var ptr2 = ret[0];
            var len2 = ret[1];
            if (ret[3]) {
                ptr2 = 0; len2 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred3_0 = ptr2;
            deferred3_1 = len2;
            return getStringFromWasm0(ptr2, len2);
        } finally {
            wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
        }
    }
    /**
     * @param {string} workstream_id
     * @param {string} to_agent
     * @param {string} manifest_json
     * @returns {string}
     */
    reconstructedContinuationProofJSON(workstream_id, to_agent, manifest_json) {
        let deferred5_0;
        let deferred5_1;
        try {
            const ptr0 = passStringToWasm0(workstream_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len0 = WASM_VECTOR_LEN;
            const ptr1 = passStringToWasm0(to_agent, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            const ptr2 = passStringToWasm0(manifest_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len2 = WASM_VECTOR_LEN;
            const ret = wasm.wasmworkgraph_reconstructedContinuationProofJSON(this.__wbg_ptr, ptr0, len0, ptr1, len1, ptr2, len2);
            var ptr4 = ret[0];
            var len4 = ret[1];
            if (ret[3]) {
                ptr4 = 0; len4 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred5_0 = ptr4;
            deferred5_1 = len4;
            return getStringFromWasm0(ptr4, len4);
        } finally {
            wasm.__wbindgen_free(deferred5_0, deferred5_1, 1);
        }
    }
    /**
     * @param {string} receipt_json
     * @param {string} agent_id
     * @param {string} session_id
     * @returns {string}
     */
    recordContextReceiptJSON(receipt_json, agent_id, session_id) {
        let deferred5_0;
        let deferred5_1;
        try {
            const ptr0 = passStringToWasm0(receipt_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len0 = WASM_VECTOR_LEN;
            const ptr1 = passStringToWasm0(agent_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            const ptr2 = passStringToWasm0(session_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len2 = WASM_VECTOR_LEN;
            const ret = wasm.wasmworkgraph_recordContextReceiptJSON(this.__wbg_ptr, ptr0, len0, ptr1, len1, ptr2, len2);
            var ptr4 = ret[0];
            var len4 = ret[1];
            if (ret[3]) {
                ptr4 = 0; len4 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred5_0 = ptr4;
            deferred5_1 = len4;
            return getStringFromWasm0(ptr4, len4);
        } finally {
            wasm.__wbindgen_free(deferred5_0, deferred5_1, 1);
        }
    }
    /**
     * @param {string} route_json
     * @param {string} outcome_json
     * @param {string} verification_json
     * @param {string | null} [invalidated_commitments_json]
     * @returns {string}
     */
    recordExecutionChainJSON(route_json, outcome_json, verification_json, invalidated_commitments_json) {
        let deferred6_0;
        let deferred6_1;
        try {
            const ptr0 = passStringToWasm0(route_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len0 = WASM_VECTOR_LEN;
            const ptr1 = passStringToWasm0(outcome_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            const ptr2 = passStringToWasm0(verification_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len2 = WASM_VECTOR_LEN;
            var ptr3 = isLikeNone(invalidated_commitments_json) ? 0 : passStringToWasm0(invalidated_commitments_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len3 = WASM_VECTOR_LEN;
            const ret = wasm.wasmworkgraph_recordExecutionChainJSON(this.__wbg_ptr, ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3);
            var ptr5 = ret[0];
            var len5 = ret[1];
            if (ret[3]) {
                ptr5 = 0; len5 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred6_0 = ptr5;
            deferred6_1 = len5;
            return getStringFromWasm0(ptr5, len5);
        } finally {
            wasm.__wbindgen_free(deferred6_0, deferred6_1, 1);
        }
    }
    /**
     * @param {string} memory_json
     * @param {number} now_ms
     * @param {string | null} [superseded_ids_json]
     * @returns {string}
     */
    recordMemoryJSON(memory_json, now_ms, superseded_ids_json) {
        let deferred4_0;
        let deferred4_1;
        try {
            const ptr0 = passStringToWasm0(memory_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len0 = WASM_VECTOR_LEN;
            var ptr1 = isLikeNone(superseded_ids_json) ? 0 : passStringToWasm0(superseded_ids_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len1 = WASM_VECTOR_LEN;
            const ret = wasm.wasmworkgraph_recordMemoryJSON(this.__wbg_ptr, ptr0, len0, now_ms, ptr1, len1);
            var ptr3 = ret[0];
            var len3 = ret[1];
            if (ret[3]) {
                ptr3 = 0; len3 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred4_0 = ptr3;
            deferred4_1 = len3;
            return getStringFromWasm0(ptr3, len3);
        } finally {
            wasm.__wbindgen_free(deferred4_0, deferred4_1, 1);
        }
    }
    /**
     * @returns {string}
     */
    get repoId() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.wasmworkgraph_repoId(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * @param {string | null | undefined} workstream_id
     * @param {number} max_evidence
     * @param {boolean} pretty
     * @returns {string}
     */
    resumeJSON(workstream_id, max_evidence, pretty) {
        let deferred3_0;
        let deferred3_1;
        try {
            var ptr0 = isLikeNone(workstream_id) ? 0 : passStringToWasm0(workstream_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len0 = WASM_VECTOR_LEN;
            const ret = wasm.wasmworkgraph_resumeJSON(this.__wbg_ptr, ptr0, len0, max_evidence, pretty);
            var ptr2 = ret[0];
            var len2 = ret[1];
            if (ret[3]) {
                ptr2 = 0; len2 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred3_0 = ptr2;
            deferred3_1 = len2;
            return getStringFromWasm0(ptr2, len2);
        } finally {
            wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
        }
    }
    /**
     * @returns {bigint}
     */
    get revision() {
        const ret = wasm.wasmworkgraph_revision(this.__wbg_ptr);
        return BigInt.asUintN(64, ret);
    }
    /**
     * @param {boolean} pretty
     * @returns {string}
     */
    snapshotJSON(pretty) {
        let deferred2_0;
        let deferred2_1;
        try {
            const ret = wasm.wasmworkgraph_snapshotJSON(this.__wbg_ptr, pretty);
            var ptr1 = ret[0];
            var len1 = ret[1];
            if (ret[3]) {
                ptr1 = 0; len1 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred2_0 = ptr1;
            deferred2_1 = len1;
            return getStringFromWasm0(ptr1, len1);
        } finally {
            wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
        }
    }
    /**
     * @returns {string}
     */
    summaryJSON() {
        let deferred2_0;
        let deferred2_1;
        try {
            const ret = wasm.wasmworkgraph_summaryJSON(this.__wbg_ptr);
            var ptr1 = ret[0];
            var len1 = ret[1];
            if (ret[3]) {
                ptr1 = 0; len1 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred2_0 = ptr1;
            deferred2_1 = len1;
            return getStringFromWasm0(ptr1, len1);
        } finally {
            wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
        }
    }
    /**
     * @param {boolean} pretty
     * @returns {string}
     */
    unfinishedJSON(pretty) {
        let deferred2_0;
        let deferred2_1;
        try {
            const ret = wasm.wasmworkgraph_unfinishedJSON(this.__wbg_ptr, pretty);
            var ptr1 = ret[0];
            var len1 = ret[1];
            if (ret[3]) {
                ptr1 = 0; len1 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred2_0 = ptr1;
            deferred2_1 = len1;
            return getStringFromWasm0(ptr1, len1);
        } finally {
            wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
        }
    }
    /**
     * @param {string} receipt_json
     * @returns {boolean}
     */
    static verifyHandoffIntegrityJSON(receipt_json) {
        const ptr0 = passStringToWasm0(receipt_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmworkgraph_verifyHandoffIntegrityJSON(ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] !== 0;
    }
    /**
     * @param {string} receipt_json
     * @returns {boolean}
     */
    verifyHandoffJSON(receipt_json) {
        const ptr0 = passStringToWasm0(receipt_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmworkgraph_verifyHandoffJSON(this.__wbg_ptr, ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] !== 0;
    }
}
if (Symbol.dispose) WasmWorkGraph.prototype[Symbol.dispose] = WasmWorkGraph.prototype.free;
exports.WasmWorkGraph = WasmWorkGraph;

/**
 * @param {string} query
 * @returns {string}
 */
function classify_learning_query(query) {
    let deferred2_0;
    let deferred2_1;
    try {
        const ptr0 = passStringToWasm0(query, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.classify_learning_query(ptr0, len0);
        deferred2_0 = ret[0];
        deferred2_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
    }
}
exports.classify_learning_query = classify_learning_query;

/**
 * @param {bigint} prev_hash
 * @param {string} current_query
 * @param {number} elapsed_s
 * @param {number} time_window_s
 * @param {number} rephrase_threshold
 * @param {number} topic_change_threshold
 * @returns {any}
 */
function classify_query_transition(prev_hash, current_query, elapsed_s, time_window_s, rephrase_threshold, topic_change_threshold) {
    const ptr0 = passStringToWasm0(current_query, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.classify_query_transition(prev_hash, ptr0, len0, elapsed_s, time_window_s, rephrase_threshold, topic_change_threshold);
    return ret;
}
exports.classify_query_transition = classify_query_transition;

/**
 * Build a canonical receipt envelope and return it as canonical JSON.
 *
 * Reference lists arrive as JSON arrays rather than `Box<[JsString]>` so there
 * is one decoding path shared with the other bindings here, and so an empty
 * list is expressed the same way in both runtimes.
 * @param {string} repository_id
 * @param {string} repository_commitment
 * @param {string} graph_commitment
 * @param {string} work_scope_id
 * @param {string | null} [source_commitment]
 * @param {string | null} [selected_refs_json]
 * @param {string | null} [omitted_refs_json]
 * @param {string | null} [pinned_refs_json]
 * @param {string | null} [recoverable_refs_json]
 * @param {string | null} [recovery_handles_json]
 * @param {string | null} [evidence_ids_json]
 * @param {number | null} [budget_tokens]
 * @param {string | null} [selection_policy]
 * @param {string | null} [execution_id]
 * @param {number | null} [created_at_ms]
 * @returns {string}
 */
function contextReceiptBuildJSON(repository_id, repository_commitment, graph_commitment, work_scope_id, source_commitment, selected_refs_json, omitted_refs_json, pinned_refs_json, recoverable_refs_json, recovery_handles_json, evidence_ids_json, budget_tokens, selection_policy, execution_id, created_at_ms) {
    let deferred15_0;
    let deferred15_1;
    try {
        const ptr0 = passStringToWasm0(repository_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(repository_commitment, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passStringToWasm0(graph_commitment, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len2 = WASM_VECTOR_LEN;
        const ptr3 = passStringToWasm0(work_scope_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len3 = WASM_VECTOR_LEN;
        var ptr4 = isLikeNone(source_commitment) ? 0 : passStringToWasm0(source_commitment, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len4 = WASM_VECTOR_LEN;
        var ptr5 = isLikeNone(selected_refs_json) ? 0 : passStringToWasm0(selected_refs_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len5 = WASM_VECTOR_LEN;
        var ptr6 = isLikeNone(omitted_refs_json) ? 0 : passStringToWasm0(omitted_refs_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len6 = WASM_VECTOR_LEN;
        var ptr7 = isLikeNone(pinned_refs_json) ? 0 : passStringToWasm0(pinned_refs_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len7 = WASM_VECTOR_LEN;
        var ptr8 = isLikeNone(recoverable_refs_json) ? 0 : passStringToWasm0(recoverable_refs_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len8 = WASM_VECTOR_LEN;
        var ptr9 = isLikeNone(recovery_handles_json) ? 0 : passStringToWasm0(recovery_handles_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len9 = WASM_VECTOR_LEN;
        var ptr10 = isLikeNone(evidence_ids_json) ? 0 : passStringToWasm0(evidence_ids_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len10 = WASM_VECTOR_LEN;
        var ptr11 = isLikeNone(selection_policy) ? 0 : passStringToWasm0(selection_policy, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len11 = WASM_VECTOR_LEN;
        var ptr12 = isLikeNone(execution_id) ? 0 : passStringToWasm0(execution_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len12 = WASM_VECTOR_LEN;
        const ret = wasm.contextReceiptBuildJSON(ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, ptr6, len6, ptr7, len7, ptr8, len8, ptr9, len9, ptr10, len10, isLikeNone(budget_tokens) ? 0x100000001 : (budget_tokens) >>> 0, ptr11, len11, ptr12, len12, !isLikeNone(created_at_ms), isLikeNone(created_at_ms) ? 0 : created_at_ms);
        var ptr14 = ret[0];
        var len14 = ret[1];
        if (ret[3]) {
            ptr14 = 0; len14 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred15_0 = ptr14;
        deferred15_1 = len14;
        return getStringFromWasm0(ptr14, len14);
    } finally {
        wasm.__wbindgen_free(deferred15_0, deferred15_1, 1);
    }
}
exports.contextReceiptBuildJSON = contextReceiptBuildJSON;

/**
 * The commitment carried by a verified envelope.
 * @param {string} receipt_json
 * @returns {string}
 */
function contextReceiptCommitment(receipt_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(receipt_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.contextReceiptCommitment(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
}
exports.contextReceiptCommitment = contextReceiptCommitment;

/**
 * Project a verified envelope into the Work Graph reference form, as JSON.
 * @param {string} receipt_json
 * @param {string} workstream_id
 * @param {string} agent_id
 * @param {string} session_id
 * @returns {string}
 */
function contextReceiptGraphRefJSON(receipt_json, workstream_id, agent_id, session_id) {
    let deferred6_0;
    let deferred6_1;
    try {
        const ptr0 = passStringToWasm0(receipt_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(workstream_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passStringToWasm0(agent_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len2 = WASM_VECTOR_LEN;
        const ptr3 = passStringToWasm0(session_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len3 = WASM_VECTOR_LEN;
        const ret = wasm.contextReceiptGraphRefJSON(ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3);
        var ptr5 = ret[0];
        var len5 = ret[1];
        if (ret[3]) {
            ptr5 = 0; len5 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred6_0 = ptr5;
        deferred6_1 = len5;
        return getStringFromWasm0(ptr5, len5);
    } finally {
        wasm.__wbindgen_free(deferred6_0, deferred6_1, 1);
    }
}
exports.contextReceiptGraphRefJSON = contextReceiptGraphRefJSON;

/**
 * Schema version this build implements.
 * @returns {number}
 */
function contextReceiptSchemaVersion() {
    const ret = wasm.contextReceiptSchemaVersion();
    return ret >>> 0;
}
exports.contextReceiptSchemaVersion = contextReceiptSchemaVersion;

/**
 * Parse and verify an envelope, returning its canonical JSON.
 *
 * Fails closed on a commitment that does not recompute and on an unrecognised
 * schema version — a caller cannot obtain an unverified envelope here.
 * @param {string} receipt_json
 * @returns {string}
 */
function contextReceiptVerifyJSON(receipt_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(receipt_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.contextReceiptVerifyJSON(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
}
exports.contextReceiptVerifyJSON = contextReceiptVerifyJSON;

/**
 * @param {string} prev_chain_hash
 * @param {string} event_id
 * @param {string} payload_json
 * @returns {string}
 */
function governanceComputeAuditChainHash(prev_chain_hash, event_id, payload_json) {
    let deferred4_0;
    let deferred4_1;
    try {
        const ptr0 = passStringToWasm0(prev_chain_hash, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(event_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passStringToWasm0(payload_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len2 = WASM_VECTOR_LEN;
        const ret = wasm.governanceComputeAuditChainHash(ptr0, len0, ptr1, len1, ptr2, len2);
        deferred4_0 = ret[0];
        deferred4_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred4_0, deferred4_1, 1);
    }
}
exports.governanceComputeAuditChainHash = governanceComputeAuditChainHash;

/**
 * Compute the full chain hash for an audit entry supplied as JSON.
 *
 * Mirrors the PyO3 `governance_compute_audit_chain_hash_v2`, and calls the
 * same engine function, so a chain written from Node and one written from
 * Python verify identically.
 *
 * Writers should use this. `governanceComputeAuditChainHash` commits to the
 * payload alone, leaving the acting agent, the timestamp and `allowed` -- the
 * authorization decision itself -- outside the commitment; it is kept only so
 * existing archives keep verifying.
 * @param {string} prev_chain_hash
 * @param {string} entry_json
 * @returns {string}
 */
function governanceComputeAuditChainHashV2(prev_chain_hash, entry_json) {
    let deferred4_0;
    let deferred4_1;
    try {
        const ptr0 = passStringToWasm0(prev_chain_hash, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(entry_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ret = wasm.governanceComputeAuditChainHashV2(ptr0, len0, ptr1, len1);
        var ptr3 = ret[0];
        var len3 = ret[1];
        if (ret[3]) {
            ptr3 = 0; len3 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred4_0 = ptr3;
        deferred4_1 = len3;
        return getStringFromWasm0(ptr3, len3);
    } finally {
        wasm.__wbindgen_free(deferred4_0, deferred4_1, 1);
    }
}
exports.governanceComputeAuditChainHashV2 = governanceComputeAuditChainHashV2;

/**
 * @param {string} payload_json
 * @param {string} key
 * @returns {string}
 */
function governanceComputeIdentityToken(payload_json, key) {
    let deferred4_0;
    let deferred4_1;
    try {
        const ptr0 = passStringToWasm0(payload_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(key, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ret = wasm.governanceComputeIdentityToken(ptr0, len0, ptr1, len1);
        var ptr3 = ret[0];
        var len3 = ret[1];
        if (ret[3]) {
            ptr3 = 0; len3 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred4_0 = ptr3;
        deferred4_1 = len3;
        return getStringFromWasm0(ptr3, len3);
    } finally {
        wasm.__wbindgen_free(deferred4_0, deferred4_1, 1);
    }
}
exports.governanceComputeIdentityToken = governanceComputeIdentityToken;

/**
 * @param {string} signals_json
 * @returns {string}
 */
function governanceComputeRisk(signals_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(signals_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.governanceComputeRisk(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
}
exports.governanceComputeRisk = governanceComputeRisk;

/**
 * @param {string} identity_json
 * @param {string} scope
 * @param {string} resource
 * @param {string} risk_level
 * @param {string} policy_json
 * @returns {string}
 */
function governanceEvaluatePolicy(identity_json, scope, resource, risk_level, policy_json) {
    let deferred7_0;
    let deferred7_1;
    try {
        const ptr0 = passStringToWasm0(identity_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(scope, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passStringToWasm0(resource, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len2 = WASM_VECTOR_LEN;
        const ptr3 = passStringToWasm0(risk_level, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len3 = WASM_VECTOR_LEN;
        const ptr4 = passStringToWasm0(policy_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len4 = WASM_VECTOR_LEN;
        const ret = wasm.governanceEvaluatePolicy(ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4);
        var ptr6 = ret[0];
        var len6 = ret[1];
        if (ret[3]) {
            ptr6 = 0; len6 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred7_0 = ptr6;
        deferred7_1 = len6;
        return getStringFromWasm0(ptr6, len6);
    } finally {
        wasm.__wbindgen_free(deferred7_0, deferred7_1, 1);
    }
}
exports.governanceEvaluatePolicy = governanceEvaluatePolicy;

/**
 * @param {string} entity_type
 * @param {string} actor_id
 * @param {string} subject_id
 * @param {bigint} created_at_ms
 * @param {string} correlation_id
 * @returns {string}
 */
function governanceProvenanceNodeId(entity_type, actor_id, subject_id, created_at_ms, correlation_id) {
    let deferred5_0;
    let deferred5_1;
    try {
        const ptr0 = passStringToWasm0(entity_type, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(actor_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passStringToWasm0(subject_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len2 = WASM_VECTOR_LEN;
        const ptr3 = passStringToWasm0(correlation_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len3 = WASM_VECTOR_LEN;
        const ret = wasm.governanceProvenanceNodeId(ptr0, len0, ptr1, len1, ptr2, len2, created_at_ms, ptr3, len3);
        deferred5_0 = ret[0];
        deferred5_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred5_0, deferred5_1, 1);
    }
}
exports.governanceProvenanceNodeId = governanceProvenanceNodeId;

/**
 * @param {string} tool_name
 * @param {string} schema_json
 * @param {string | null} [known_good_hash]
 * @returns {string}
 */
function governanceScanToolSchema(tool_name, schema_json, known_good_hash) {
    let deferred5_0;
    let deferred5_1;
    try {
        const ptr0 = passStringToWasm0(tool_name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(schema_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        var ptr2 = isLikeNone(known_good_hash) ? 0 : passStringToWasm0(known_good_hash, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len2 = WASM_VECTOR_LEN;
        const ret = wasm.governanceScanToolSchema(ptr0, len0, ptr1, len1, ptr2, len2);
        var ptr4 = ret[0];
        var len4 = ret[1];
        if (ret[3]) {
            ptr4 = 0; len4 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred5_0 = ptr4;
        deferred5_1 = len4;
        return getStringFromWasm0(ptr4, len4);
    } finally {
        wasm.__wbindgen_free(deferred5_0, deferred5_1, 1);
    }
}
exports.governanceScanToolSchema = governanceScanToolSchema;

/**
 * @param {string} change_json
 * @returns {string}
 */
function governanceStandardRiskSignals(change_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(change_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.governanceStandardRiskSignals(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
}
exports.governanceStandardRiskSignals = governanceStandardRiskSignals;

/**
 * @param {string} entries_json
 * @returns {string}
 */
function governanceVerifyAuditChain(entries_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(entries_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.governanceVerifyAuditChain(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
}
exports.governanceVerifyAuditChain = governanceVerifyAuditChain;

/**
 * @param {string} payload_json
 * @param {string} token
 * @param {string} key
 * @returns {boolean}
 */
function governanceVerifyIdentityToken(payload_json, token, key) {
    const ptr0 = passStringToWasm0(payload_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ptr1 = passStringToWasm0(token, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len1 = WASM_VECTOR_LEN;
    const ptr2 = passStringToWasm0(key, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len2 = WASM_VECTOR_LEN;
    const ret = wasm.governanceVerifyIdentityToken(ptr0, len0, ptr1, len1, ptr2, len2);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return ret[0] !== 0;
}
exports.governanceVerifyIdentityToken = governanceVerifyIdentityToken;

/**
 * May this memory be injected, and why.
 *
 * No score parameter, by design — section 10's "do not let similarity score
 * imply truth" is enforced by the signature in both runtimes alike.
 * @param {string} record_json
 * @param {number} now_ms
 * @param {string | null} [superseded_ids_json]
 * @returns {string}
 */
function memoryRecordAdmissibility(record_json, now_ms, superseded_ids_json) {
    let deferred4_0;
    let deferred4_1;
    try {
        const ptr0 = passStringToWasm0(record_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        var ptr1 = isLikeNone(superseded_ids_json) ? 0 : passStringToWasm0(superseded_ids_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len1 = WASM_VECTOR_LEN;
        const ret = wasm.memoryRecordAdmissibility(ptr0, len0, now_ms, ptr1, len1);
        var ptr3 = ret[0];
        var len3 = ret[1];
        if (ret[3]) {
            ptr3 = 0; len3 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred4_0 = ptr3;
        deferred4_1 = len3;
        return getStringFromWasm0(ptr3, len3);
    } finally {
        wasm.__wbindgen_free(deferred4_0, deferred4_1, 1);
    }
}
exports.memoryRecordAdmissibility = memoryRecordAdmissibility;

/**
 * Build a memory record and return it as canonical JSON.
 * @param {string} repository_id
 * @param {string} content_reference
 * @param {string} trust_state
 * @param {string | null} [task_id]
 * @param {string | null} [workstream_id]
 * @param {string | null} [source_agent]
 * @param {string | null} [source_session]
 * @param {string | null} [source_execution]
 * @param {string | null} [content_commitment]
 * @param {string | null} [evidence_ids_json]
 * @param {number | null} [created_at_ms]
 * @param {number | null} [observed_at_ms]
 * @param {number | null} [valid_until_ms]
 * @param {string | null} [supersedes_json]
 * @param {string | null} [contradicted_by_json]
 * @param {string | null} [recovery_handle]
 * @returns {string}
 */
function memoryRecordBuildJSON(repository_id, content_reference, trust_state, task_id, workstream_id, source_agent, source_session, source_execution, content_commitment, evidence_ids_json, created_at_ms, observed_at_ms, valid_until_ms, supersedes_json, contradicted_by_json, recovery_handle) {
    let deferred15_0;
    let deferred15_1;
    try {
        const ptr0 = passStringToWasm0(repository_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(content_reference, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passStringToWasm0(trust_state, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len2 = WASM_VECTOR_LEN;
        var ptr3 = isLikeNone(task_id) ? 0 : passStringToWasm0(task_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len3 = WASM_VECTOR_LEN;
        var ptr4 = isLikeNone(workstream_id) ? 0 : passStringToWasm0(workstream_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len4 = WASM_VECTOR_LEN;
        var ptr5 = isLikeNone(source_agent) ? 0 : passStringToWasm0(source_agent, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len5 = WASM_VECTOR_LEN;
        var ptr6 = isLikeNone(source_session) ? 0 : passStringToWasm0(source_session, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len6 = WASM_VECTOR_LEN;
        var ptr7 = isLikeNone(source_execution) ? 0 : passStringToWasm0(source_execution, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len7 = WASM_VECTOR_LEN;
        var ptr8 = isLikeNone(content_commitment) ? 0 : passStringToWasm0(content_commitment, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len8 = WASM_VECTOR_LEN;
        var ptr9 = isLikeNone(evidence_ids_json) ? 0 : passStringToWasm0(evidence_ids_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len9 = WASM_VECTOR_LEN;
        var ptr10 = isLikeNone(supersedes_json) ? 0 : passStringToWasm0(supersedes_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len10 = WASM_VECTOR_LEN;
        var ptr11 = isLikeNone(contradicted_by_json) ? 0 : passStringToWasm0(contradicted_by_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len11 = WASM_VECTOR_LEN;
        var ptr12 = isLikeNone(recovery_handle) ? 0 : passStringToWasm0(recovery_handle, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len12 = WASM_VECTOR_LEN;
        const ret = wasm.memoryRecordBuildJSON(ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, ptr6, len6, ptr7, len7, ptr8, len8, ptr9, len9, !isLikeNone(created_at_ms), isLikeNone(created_at_ms) ? 0 : created_at_ms, !isLikeNone(observed_at_ms), isLikeNone(observed_at_ms) ? 0 : observed_at_ms, !isLikeNone(valid_until_ms), isLikeNone(valid_until_ms) ? 0 : valid_until_ms, ptr10, len10, ptr11, len11, ptr12, len12);
        var ptr14 = ret[0];
        var len14 = ret[1];
        if (ret[3]) {
            ptr14 = 0; len14 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred15_0 = ptr14;
        deferred15_1 = len14;
        return getStringFromWasm0(ptr14, len14);
    } finally {
        wasm.__wbindgen_free(deferred15_0, deferred15_1, 1);
    }
}
exports.memoryRecordBuildJSON = memoryRecordBuildJSON;

/**
 * Schema version this build implements for memory records.
 * @returns {number}
 */
function memoryRecordSchemaVersion() {
    const ret = wasm.memoryRecordSchemaVersion();
    return ret >>> 0;
}
exports.memoryRecordSchemaVersion = memoryRecordSchemaVersion;

/**
 * Parse and check a memory record, returning its canonical JSON.
 * @param {string} record_json
 * @returns {string}
 */
function memoryRecordVerifyJSON(record_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(record_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.memoryRecordVerifyJSON(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
}
exports.memoryRecordVerifyJSON = memoryRecordVerifyJSON;

/**
 * @param {string} input_json
 * @returns {string}
 */
function modelExecutionOutcomeBuildJSON(input_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(input_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.modelExecutionOutcomeBuildJSON(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
}
exports.modelExecutionOutcomeBuildJSON = modelExecutionOutcomeBuildJSON;

/**
 * @param {string} value_json
 * @returns {string}
 */
function modelExecutionOutcomeVerifyJSON(value_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(value_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.modelExecutionOutcomeVerifyJSON(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
}
exports.modelExecutionOutcomeVerifyJSON = modelExecutionOutcomeVerifyJSON;

/**
 * @param {string} episodes_json
 * @returns {any}
 */
function optimize_task_profiles(episodes_json) {
    const ptr0 = passStringToWasm0(episodes_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ret = wasm.optimize_task_profiles(ptr0, len0);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}
exports.optimize_task_profiles = optimize_task_profiles;

/**
 * @param {string} query
 * @returns {string}
 */
function qccr_expand_query(query) {
    let deferred2_0;
    let deferred2_1;
    try {
        const ptr0 = passStringToWasm0(query, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.qccr_expand_query(ptr0, len0);
        deferred2_0 = ret[0];
        deferred2_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
    }
}
exports.qccr_expand_query = qccr_expand_query;

/**
 * @param {string[]} sources
 * @param {string[]} texts
 * @param {string} query
 * @param {string} overrides_json
 * @returns {string}
 */
function qccr_rank_files(sources, texts, query, overrides_json) {
    let deferred5_0;
    let deferred5_1;
    try {
        const ptr0 = passArrayJsValueToWasm0(sources, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passArrayJsValueToWasm0(texts, wasm.__wbindgen_malloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passStringToWasm0(query, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len2 = WASM_VECTOR_LEN;
        const ptr3 = passStringToWasm0(overrides_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len3 = WASM_VECTOR_LEN;
        const ret = wasm.qccr_rank_files(ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3);
        deferred5_0 = ret[0];
        deferred5_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred5_0, deferred5_1, 1);
    }
}
exports.qccr_rank_files = qccr_rank_files;

/**
 * @param {string} fragments_json
 * @param {number} token_budget
 * @param {string} query
 * @param {string} overrides_json
 * @param {string} preferred_json
 * @returns {string}
 */
function qccr_select(fragments_json, token_budget, query, overrides_json, preferred_json) {
    let deferred5_0;
    let deferred5_1;
    try {
        const ptr0 = passStringToWasm0(fragments_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(query, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passStringToWasm0(overrides_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len2 = WASM_VECTOR_LEN;
        const ptr3 = passStringToWasm0(preferred_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len3 = WASM_VECTOR_LEN;
        const ret = wasm.qccr_select(ptr0, len0, token_budget, ptr1, len1, ptr2, len2, ptr3, len3);
        deferred5_0 = ret[0];
        deferred5_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred5_0, deferred5_1, 1);
    }
}
exports.qccr_select = qccr_select;

/**
 * Build a recovery handle and return it as canonical JSON.
 *
 * Throws when a disposition promises recovery without the means to honour it.
 * @param {string} repository_id
 * @param {string} receipt_id
 * @param {string} disposition
 * @param {string | null} [source_ref]
 * @param {string | null} [source_commitment]
 * @param {string | null} [fragment_commitment]
 * @param {number | null} [byte_start]
 * @param {number | null} [byte_end]
 * @param {string | null} [version]
 * @param {string | null} [storage_locator]
 * @param {number | null} [observed_at_ms]
 * @returns {string}
 */
function recoveryHandleBuildJSON(repository_id, receipt_id, disposition, source_ref, source_commitment, fragment_commitment, byte_start, byte_end, version, storage_locator, observed_at_ms) {
    let deferred10_0;
    let deferred10_1;
    try {
        const ptr0 = passStringToWasm0(repository_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(receipt_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passStringToWasm0(disposition, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len2 = WASM_VECTOR_LEN;
        var ptr3 = isLikeNone(source_ref) ? 0 : passStringToWasm0(source_ref, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len3 = WASM_VECTOR_LEN;
        var ptr4 = isLikeNone(source_commitment) ? 0 : passStringToWasm0(source_commitment, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len4 = WASM_VECTOR_LEN;
        var ptr5 = isLikeNone(fragment_commitment) ? 0 : passStringToWasm0(fragment_commitment, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len5 = WASM_VECTOR_LEN;
        var ptr6 = isLikeNone(version) ? 0 : passStringToWasm0(version, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len6 = WASM_VECTOR_LEN;
        var ptr7 = isLikeNone(storage_locator) ? 0 : passStringToWasm0(storage_locator, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len7 = WASM_VECTOR_LEN;
        const ret = wasm.recoveryHandleBuildJSON(ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, !isLikeNone(byte_start), isLikeNone(byte_start) ? 0 : byte_start, !isLikeNone(byte_end), isLikeNone(byte_end) ? 0 : byte_end, ptr6, len6, ptr7, len7, !isLikeNone(observed_at_ms), isLikeNone(observed_at_ms) ? 0 : observed_at_ms);
        var ptr9 = ret[0];
        var len9 = ret[1];
        if (ret[3]) {
            ptr9 = 0; len9 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred10_0 = ptr9;
        deferred10_1 = len9;
        return getStringFromWasm0(ptr9, len9);
    } finally {
        wasm.__wbindgen_free(deferred10_0, deferred10_1, 1);
    }
}
exports.recoveryHandleBuildJSON = recoveryHandleBuildJSON;

/**
 * Schema version this build implements for recovery handles.
 * @returns {number}
 */
function recoveryHandleSchemaVersion() {
    const ret = wasm.recoveryHandleSchemaVersion();
    return ret >>> 0;
}
exports.recoveryHandleSchemaVersion = recoveryHandleSchemaVersion;

/**
 * Check recovered bytes against the handle's commitment.
 *
 * Returns `verified`, `commitment_mismatch` or `not_recoverable`.
 * @param {string} handle_json
 * @param {Uint8Array} payload
 * @returns {string}
 */
function recoveryHandleVerifyBytes(handle_json, payload) {
    let deferred4_0;
    let deferred4_1;
    try {
        const ptr0 = passStringToWasm0(handle_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passArray8ToWasm0(payload, wasm.__wbindgen_malloc);
        const len1 = WASM_VECTOR_LEN;
        const ret = wasm.recoveryHandleVerifyBytes(ptr0, len0, ptr1, len1);
        var ptr3 = ret[0];
        var len3 = ret[1];
        if (ret[3]) {
            ptr3 = 0; len3 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred4_0 = ptr3;
        deferred4_1 = len3;
        return getStringFromWasm0(ptr3, len3);
    } finally {
        wasm.__wbindgen_free(deferred4_0, deferred4_1, 1);
    }
}
exports.recoveryHandleVerifyBytes = recoveryHandleVerifyBytes;

/**
 * Parse and check a handle, returning its canonical JSON.
 * @param {string} handle_json
 * @returns {string}
 */
function recoveryHandleVerifyJSON(handle_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(handle_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.recoveryHandleVerifyJSON(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
}
exports.recoveryHandleVerifyJSON = recoveryHandleVerifyJSON;

/**
 * @param {string} episodes_json
 * @param {string} current_weights_json
 * @returns {any}
 */
function reward_weighted_optimize(episodes_json, current_weights_json) {
    const ptr0 = passStringToWasm0(episodes_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len0 = WASM_VECTOR_LEN;
    const ptr1 = passStringToWasm0(current_weights_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
    const len1 = WASM_VECTOR_LEN;
    const ret = wasm.reward_weighted_optimize(ptr0, len0, ptr1, len1);
    if (ret[2]) {
        throw takeFromExternrefTable0(ret[1]);
    }
    return takeFromExternrefTable0(ret[0]);
}
exports.reward_weighted_optimize = reward_weighted_optimize;

/**
 * @param {string} input_json
 * @returns {string}
 */
function routingDecisionBuildJSON(input_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(input_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.routingDecisionBuildJSON(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
}
exports.routingDecisionBuildJSON = routingDecisionBuildJSON;

/**
 * @param {string} value_json
 * @returns {string}
 */
function routingDecisionVerifyJSON(value_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(value_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.routingDecisionVerifyJSON(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
}
exports.routingDecisionVerifyJSON = routingDecisionVerifyJSON;

/**
 * @param {string} input_json
 * @returns {string}
 */
function verificationRecordBuildJSON(input_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(input_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.verificationRecordBuildJSON(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
}
exports.verificationRecordBuildJSON = verificationRecordBuildJSON;

/**
 * @param {string} value_json
 * @param {string} current_repository_commitment
 * @param {number} now_ms
 * @param {string | null} [invalidated_commitments_json]
 * @returns {string}
 */
function verificationRecordFreshness(value_json, current_repository_commitment, now_ms, invalidated_commitments_json) {
    let deferred5_0;
    let deferred5_1;
    try {
        const ptr0 = passStringToWasm0(value_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(current_repository_commitment, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        var ptr2 = isLikeNone(invalidated_commitments_json) ? 0 : passStringToWasm0(invalidated_commitments_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len2 = WASM_VECTOR_LEN;
        const ret = wasm.verificationRecordFreshness(ptr0, len0, ptr1, len1, now_ms, ptr2, len2);
        var ptr4 = ret[0];
        var len4 = ret[1];
        if (ret[3]) {
            ptr4 = 0; len4 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred5_0 = ptr4;
        deferred5_1 = len4;
        return getStringFromWasm0(ptr4, len4);
    } finally {
        wasm.__wbindgen_free(deferred5_0, deferred5_1, 1);
    }
}
exports.verificationRecordFreshness = verificationRecordFreshness;

/**
 * @param {string} value_json
 * @returns {string}
 */
function verificationRecordVerifyJSON(value_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(value_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.verificationRecordVerifyJSON(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
}
exports.verificationRecordVerifyJSON = verificationRecordVerifyJSON;

/**
 * @param {Uint8Array} payload
 * @param {string} expected_commitment
 * @returns {string}
 */
function verifiedContextSnapshotVerifyBytes(payload, expected_commitment) {
    let deferred4_0;
    let deferred4_1;
    try {
        const ptr0 = passArray8ToWasm0(payload, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(expected_commitment, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ret = wasm.verifiedContextSnapshotVerifyBytes(ptr0, len0, ptr1, len1);
        var ptr3 = ret[0];
        var len3 = ret[1];
        if (ret[3]) {
            ptr3 = 0; len3 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred4_0 = ptr3;
        deferred4_1 = len3;
        return getStringFromWasm0(ptr3, len3);
    } finally {
        wasm.__wbindgen_free(deferred4_0, deferred4_1, 1);
    }
}
exports.verifiedContextSnapshotVerifyBytes = verifiedContextSnapshotVerifyBytes;

/**
 * @param {string} input_json
 * @returns {string}
 */
function workContinuationProofBuildJSON(input_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(input_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.workContinuationProofBuildJSON(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
}
exports.workContinuationProofBuildJSON = workContinuationProofBuildJSON;

/**
 * @param {string} value_json
 * @param {string} repository_id
 * @param {number} graph_revision
 * @param {string} graph_commitment
 * @returns {string}
 */
function workContinuationProofState(value_json, repository_id, graph_revision, graph_commitment) {
    let deferred5_0;
    let deferred5_1;
    try {
        const ptr0 = passStringToWasm0(value_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(repository_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passStringToWasm0(graph_commitment, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len2 = WASM_VECTOR_LEN;
        const ret = wasm.workContinuationProofState(ptr0, len0, ptr1, len1, graph_revision, ptr2, len2);
        var ptr4 = ret[0];
        var len4 = ret[1];
        if (ret[3]) {
            ptr4 = 0; len4 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred5_0 = ptr4;
        deferred5_1 = len4;
        return getStringFromWasm0(ptr4, len4);
    } finally {
        wasm.__wbindgen_free(deferred5_0, deferred5_1, 1);
    }
}
exports.workContinuationProofState = workContinuationProofState;

/**
 * @param {string} value_json
 * @returns {string}
 */
function workContinuationProofVerifyJSON(value_json) {
    let deferred3_0;
    let deferred3_1;
    try {
        const ptr0 = passStringToWasm0(value_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.workContinuationProofVerifyJSON(ptr0, len0);
        var ptr2 = ret[0];
        var len2 = ret[1];
        if (ret[3]) {
            ptr2 = 0; len2 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred3_0 = ptr2;
        deferred3_1 = len2;
        return getStringFromWasm0(ptr2, len2);
    } finally {
        wasm.__wbindgen_free(deferred3_0, deferred3_1, 1);
    }
}
exports.workContinuationProofVerifyJSON = workContinuationProofVerifyJSON;

/**
 * Canonical edge identity. See `workGraphNodeId`.
 * @param {string} from
 * @param {string} kind
 * @param {string} to
 * @returns {string}
 */
function workGraphEdgeId(from, kind, to) {
    let deferred5_0;
    let deferred5_1;
    try {
        const ptr0 = passStringToWasm0(from, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(kind, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passStringToWasm0(to, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len2 = WASM_VECTOR_LEN;
        const ret = wasm.workGraphEdgeId(ptr0, len0, ptr1, len1, ptr2, len2);
        var ptr4 = ret[0];
        var len4 = ret[1];
        if (ret[3]) {
            ptr4 = 0; len4 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred5_0 = ptr4;
        deferred5_1 = len4;
        return getStringFromWasm0(ptr4, len4);
    } finally {
        wasm.__wbindgen_free(deferred5_0, deferred5_1, 1);
    }
}
exports.workGraphEdgeId = workGraphEdgeId;

/**
 * Canonical node identity, so Node addresses artifacts exactly as Python and
 * the graph itself do. Same engine function behind all three.
 * @param {string} kind
 * @param {string} repo_id
 * @param {string} key
 * @returns {string}
 */
function workGraphNodeId(kind, repo_id, key) {
    let deferred5_0;
    let deferred5_1;
    try {
        const ptr0 = passStringToWasm0(kind, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passStringToWasm0(repo_id, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passStringToWasm0(key, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len2 = WASM_VECTOR_LEN;
        const ret = wasm.workGraphNodeId(ptr0, len0, ptr1, len1, ptr2, len2);
        var ptr4 = ret[0];
        var len4 = ret[1];
        if (ret[3]) {
            ptr4 = 0; len4 = 0;
            throw takeFromExternrefTable0(ret[2]);
        }
        deferred5_0 = ptr4;
        deferred5_1 = len4;
        return getStringFromWasm0(ptr4, len4);
    } finally {
        wasm.__wbindgen_free(deferred5_0, deferred5_1, 1);
    }
}
exports.workGraphNodeId = workGraphNodeId;

function __wbg_get_imports() {
    const import0 = {
        __proto__: null,
        __wbg___wbindgen_string_get_914df97fcfa788f2: function(arg0, arg1) {
            const obj = arg1;
            const ret = typeof(obj) === 'string' ? obj : undefined;
            var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32(arg0 + 4 * 1, len1, true);
            getDataViewMemory0().setInt32(arg0 + 4 * 0, ptr1, true);
        },
        __wbg___wbindgen_throw_81fc77679af83bc6: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbg_parse_545d11396395fbbd: function() { return handleError(function (arg0, arg1) {
            const ret = JSON.parse(getStringFromWasm0(arg0, arg1));
            return ret;
        }, arguments); },
        __wbindgen_cast_0000000000000001: function(arg0, arg1) {
            // Cast intrinsic for `Ref(String) -> Externref`.
            const ret = getStringFromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            const offset = table.grow(4);
            table.set(0, undefined);
            table.set(offset + 0, undefined);
            table.set(offset + 1, null);
            table.set(offset + 2, true);
            table.set(offset + 3, false);
        },
    };
    return {
        __proto__: null,
        "./entroly_wasm_bg.js": import0,
    };
}

const WasmCognitiveBusFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmcognitivebus_free(ptr >>> 0, 1));
const WasmEntrolyEngineFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmentrolyengine_free(ptr >>> 0, 1));
const WasmNkbeAllocatorFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmnkbeallocator_free(ptr >>> 0, 1));
const WasmTrustEngineFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmtrustengine_free(ptr >>> 0, 1));
const WasmWorkGraphFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmworkgraph_free(ptr >>> 0, 1));

function addToExternrefTable0(obj) {
    const idx = wasm.__externref_table_alloc();
    wasm.__wbindgen_externrefs.set(idx, obj);
    return idx;
}

let cachedDataViewMemory0 = null;
function getDataViewMemory0() {
    if (cachedDataViewMemory0 === null || cachedDataViewMemory0.buffer.detached === true || (cachedDataViewMemory0.buffer.detached === undefined && cachedDataViewMemory0.buffer !== wasm.memory.buffer)) {
        cachedDataViewMemory0 = new DataView(wasm.memory.buffer);
    }
    return cachedDataViewMemory0;
}

function getStringFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return decodeText(ptr, len);
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

function handleError(f, args) {
    try {
        return f.apply(this, args);
    } catch (e) {
        const idx = addToExternrefTable0(e);
        wasm.__wbindgen_exn_store(idx);
    }
}

function isLikeNone(x) {
    return x === undefined || x === null;
}

function passArray8ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 1, 1) >>> 0;
    getUint8ArrayMemory0().set(arg, ptr / 1);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArrayJsValueToWasm0(array, malloc) {
    const ptr = malloc(array.length * 4, 4) >>> 0;
    for (let i = 0; i < array.length; i++) {
        const add = addToExternrefTable0(array[i]);
        getDataViewMemory0().setUint32(ptr + 4 * i, add, true);
    }
    WASM_VECTOR_LEN = array.length;
    return ptr;
}

function passStringToWasm0(arg, malloc, realloc) {
    if (realloc === undefined) {
        const buf = cachedTextEncoder.encode(arg);
        const ptr = malloc(buf.length, 1) >>> 0;
        getUint8ArrayMemory0().subarray(ptr, ptr + buf.length).set(buf);
        WASM_VECTOR_LEN = buf.length;
        return ptr;
    }

    let len = arg.length;
    let ptr = malloc(len, 1) >>> 0;

    const mem = getUint8ArrayMemory0();

    let offset = 0;

    for (; offset < len; offset++) {
        const code = arg.charCodeAt(offset);
        if (code > 0x7F) break;
        mem[ptr + offset] = code;
    }
    if (offset !== len) {
        if (offset !== 0) {
            arg = arg.slice(offset);
        }
        ptr = realloc(ptr, len, len = offset + arg.length * 3, 1) >>> 0;
        const view = getUint8ArrayMemory0().subarray(ptr + offset, ptr + len);
        const ret = cachedTextEncoder.encodeInto(arg, view);

        offset += ret.written;
        ptr = realloc(ptr, len, offset, 1) >>> 0;
    }

    WASM_VECTOR_LEN = offset;
    return ptr;
}

function takeFromExternrefTable0(idx) {
    const value = wasm.__wbindgen_externrefs.get(idx);
    wasm.__externref_table_dealloc(idx);
    return value;
}

let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true, fatal: true });
cachedTextDecoder.decode();
function decodeText(ptr, len) {
    return cachedTextDecoder.decode(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

const cachedTextEncoder = new TextEncoder();

if (!('encodeInto' in cachedTextEncoder)) {
    cachedTextEncoder.encodeInto = function (arg, view) {
        const buf = cachedTextEncoder.encode(arg);
        view.set(buf);
        return {
            read: arg.length,
            written: buf.length
        };
    };
}

let WASM_VECTOR_LEN = 0;


  return instantiateFn(__wbg_get_imports, (instanceExports) => {
    wasm = instanceExports;
    wasm.__wbindgen_start();
    return bindExportsFromInstance(exports, () => wasm.memory);
  });
}

function createEdgeEngine(wasmSource) {
  const compiled = normalizeWasmModule(wasmSource);
  return instantiateWithResolver((getImports, finalize) => {
    const instance = new WebAssembly.Instance(compiled, getImports());
    return finalize(instance.exports);
  });
}

async function createEdgeEngineAsync(wasmSource) {
  const resolved = await wasmSource;
  return instantiateWithResolver(async (getImports, finalize) => {
    const imports = getImports();
    if (resolved instanceof WebAssembly.Module) {
      const instance = await WebAssembly.instantiate(resolved, imports);
      return finalize(instance.exports);
    }
    if (typeof Response !== 'undefined' && resolved instanceof Response) {
      if (typeof WebAssembly.instantiateStreaming === 'function') {
        const streamed = await WebAssembly.instantiateStreaming(resolved, imports);
        return finalize(streamed.instance.exports);
      }
      const bytes = await resolved.arrayBuffer();
      const instantiated = await WebAssembly.instantiate(bytes, imports);
      return finalize(instantiated.instance.exports);
    }
    if (resolved instanceof ArrayBuffer || ArrayBuffer.isView(resolved)) {
      const instantiated = await WebAssembly.instantiate(resolved, imports);
      return finalize(instantiated.instance.exports);
    }
    throw new TypeError(
      'Expected a WebAssembly.Module, Response, ArrayBuffer, or TypedArray of WASM bytes.'
    );
  });
}

module.exports = { createEdgeEngine, createEdgeEngineAsync };
