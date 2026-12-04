# Is a Cached Token Worth It? Talk outline (15 slides, ~15 min)

**Superseded for the talk itself.** The slot is 12 min + 3 min Q&A (Thu Dec 3, 2:00–3:15 pm, Room 2407, second
speaker). The deck that was built is 15 slides plus a backup limitations slide:
https://claude.ai/artifact/AZnNLCrwT9yPPXkwm7Ui4z (speaker notes carry the timings, about 11:15 in total, and say
how to read each chart). Its charts are drawn for a projector by `python make_talk_figures.py` into
`report/talk_figures/`; they use the same result files as the report figures. Slide numbers below refer to this
older outline, not to the deck. This file is still the fuller script and the Q&A list; the follow-up results
(rate test, second A100, H100, A40, real text) are filled in below.

Aagam Sachin Bothara, CS555. Figures are in `report/figures/` (use the .png files on slides). Every number
below is printed by `python make_figures.py` or comes from `report/midterm_report.tex` /
`report/final_drafts.tex`. Plan on about 1 minute per slide, with slides 6, 10 and 12 a little longer.

---

### 1. Is a Cached Token Worth It? (title)
- Measuring the energy discount of prefix caching in LLM serving.
- Spend 15 seconds on the one-line answer: a cached token costs almost nothing in energy, but the GPU's
  behavior between requests matters as much as the cache.
- **Figure:** none (or a cropped `fig_g_trace.png` as a background strip).

### 2. Motivation: everyone caches prefixes, but what does it save?
- System prompts, agent tool descriptions and RAG documents are shared across requests, so serving
  engines (SGLang's radix cache, vLLM's prefix caching) reuse their KV cache.
- API providers price a cached input token at about 10% of a fresh one. Is that the energy cost?
- RQ1: how much GPU energy does reusing a cached prefix actually save?
- RQ2: does an energy accounting model need a cached-token cost, and which kind predicts best?
- **Figure:** none. Simple graphic: prompt = [shared prefix | suffix].

### 3. "Cache on vs. off" hides three things
- **Off:** radix cache disabled. **Miss:** cache enabled but the prefix is never found (unique first token).
  **Hit:** the prefix is found.
- Hit vs. Miss is the value of reuse (primary). Miss vs. Off is the cost of the cache just being on.
- Discount D(L) = (E_Miss(L) − E_Hit(L)) / (E_Miss(L) − E_Miss(0)): the share of the prefix's energy that reuse removes.
- **Figure:** `diagram_conditions.png`.

### 4. Measurement setup and controls
- RunPod A100 80 GB SXM4 (400 W cards), SGLang 0.5.21, Qwen2.5-7B and Qwen3-8B in BF16. Also an A40 and vLLM 0.11.0.
- NVML cumulative energy counter, minus idle power (60 s with the model loaded) × duration. Windows of at least 40 requests and 30 s.
- Controls: FCFS pinned everywhere (SGLang silently swaps cache-aware policies for FCFS when the cache is off),
  exact token IDs, `ignore_eos`, flush plus one excluded warm-up per window.
- Every response's `cached_tokens` is checked: 1,016 windows and 463,572 requests, all matched. Noise floor 0.3–0.9% (CV).
- **Figure:** `diagram_pipeline.png`.

### 5. RQ1: a cached token is almost free
- Prefill only (1 output token): E_Miss grows from 15.6 J (L = 512) to 172.3 J (L = 8192), while E_Hit stays at 6.7–7.4 J.
- D = 0.986 [0.980, 0.992] to 0.995 [0.995, 0.996]. That is above the 0.9 that 10% pricing implies.
- About 0.08 mJ per cached token against about 20 mJ per recomputed one (under 0.4%).
- The cache being on costs nothing measurable: |Δon| ≤ 0.1% on SGLang and ≤ 0.3% on vLLM over 8 alternating rounds,
  and every CI includes 0. Inserting the prefix is free too (1532 vs. 1533 J warm-up at L = 8192, out 512).
- **Figure:** `fig_a_discount.png`, left panel highlighted.

### 6. RQ1: output length, not prefix length, sets the discount
- Each reused token saves 0.016–0.028 J in every cell. D shrinks only because the rest of the request grows.
- 128 output tokens: D 0.84–0.97. 512 tokens: 0.80–0.97. At out = 512 and c = 1 the result is not resolved
  (10-request windows, CI up to ±2.5).
- D ≈ a / (a + d·n_out): below 0.9 beyond about 200 output tokens (Qwen2.5) and 110 (Qwen3). Load raises D:
  at 128 tokens, 0.84–0.91 at c = 1 vs. 0.95–0.97 at c = 16.
- Generalizes: Qwen3 D 0.979–0.997 (out 1) and 0.80–0.96 (out 128). The A40 matches the A100's D to within 0.003,
  but saves 26–36% more J per token. vLLM gives D 0.995 and 0.928.
- **Figure:** `fig_a_discount.png` (all three panels).

### 7. RQ2: four ways to account for a request's energy
- Eq. 2: Ê = prefill + c_k·n_out + d·n_out·n_ctx. The variants differ only in the prefill term:
  cache-unaware (b = a), pricing (b = 0.1a), FLOP-informed (k × prefill FLOPs), explicit (a and b fitted).
- A load term (one c_k per concurrency level) is necessary: without it every variant errs by over 65%.
- Fitted on synthetic windows only (387 for Qwen2.5, 201 for Qwen3). Tested on 36 held-out replay windows per model:
  ShareGPT, agent and RAG at 1 and 4 req/s, fixed and Poisson arrivals, 56–96% of prompt tokens cached.
- **Figure:** `diagram_accounting.png`.

### 8. RQ2: ignoring the cache is clearly wrong
- Held-out MAE: cache-unaware 29.2% (Qwen2.5) and 38.9% (Qwen3). Cache-aware variants 6.1–10.3%.
  Explicit vs. unaware p = 0.004 on both models (exact sign-flip test, 9 blocks).
- Fitted cached-token cost b = −0.36 mJ [−0.67, −0.10] vs. a = 20.9 mJ (Qwen2.5), and −0.07 mJ vs. 23.4 mJ (Qwen3).
  So |b| < 2% of a.
- FLOP-informed has no cached-token parameter and does as well as fitting b: counting executed prefill FLOPs is enough.
- **Figure:** `fig_b_heldout_variants.png`, showing only the grey "without gap term" bars (build the coloured bars on slide 12).

### 9. The RAG puzzle
- Explicit underpredicts RAG at 1 req/s by 29.3% (Qwen2.5) and 19.6% (Qwen3). Agent and ShareGPT are mostly within 1–10%.
- Pricing "wins" on Qwen2.5 (7.0% vs. 10.3%), but only because its cached-token charge happens to offset the gap.
- Hypothesis A: RAG reuses many cached documents, while the synthetic Hit windows reuse one.
- Hypothesis B: the GPU draws power between requests, and closed-loop training windows never go quiet.
- **Figure:** `fig_c_heldout_groups.png`, grey bars only.

### 10. The GPU holds power after every request
- Raw trace, RAG replay at 1 req/s: after each request, power drops from about 330 W to about 115 W within 0.2 s.
  That is about 30 W above the 85 W idle, at the full 1410 MHz clock.
- It falls to idle (about 1160 MHz) only 1.5–2 s after the last request.
- In the RAG replay the GPU was quiet 72% of the time, holding about 35 J per request above idle
  (agent replay: 38% quiet, about 20 J). The midterm's missing energy was about 30 and 19 J per request.
- **Figures:** `fig_g_trace.png` (top), `fig_d_decay.png` (inset or next build).

### 11. Pinning it down: pause sweeps and a 2×2
- Pauses of 0–5 s after each RAG-shaped or agent-shaped request. A quiet stretch of g seconds costs P·min(g, T):
  P = 29.8 W [29.0, 30.8] and T = 1.36 s [1.28, 1.44] (Qwen2.5); 29.3 W and 1.35 s (Qwen3). At most about 40 J per gap.
- 2×2: 20 cached prefixes instead of 1 changes energy by +0.04 J [−0.40, +0.47]. A 0.7 s pause adds +21.1 J [18.9, 23.2],
  about a third of the 61 J request. There is no interaction.
- Hypothesis A (many documents) is ruled out; hypothesis B explains the gap.
- **Figures:** `fig_e_gap_cost.png` (left), `fig_f_2x2.png` (right).

### 12. A gap term fixes the RAG error
- Add P·min(g, T) for each quiet stretch in a replay window, with P and T from the pause sweeps only (no held-out tuning).
- Explicit MAE drops from 10.3% to 5.2% (Qwen2.5) and from 6.4% to 3.9% (Qwen3). FLOP-informed drops to 4.2% and 3.6%.
- RAG at 1 req/s goes from −29.3% to −8.4% (Qwen2.5) and from −19.6% to −0.1% (Qwen3).
- Pricing's lead disappears (Qwen3 9.5% vs. explicit 3.9%, p = 0.016, exploratory). Cache-unaware gets worse (34.3%, 43.6%).
- **Figures:** `fig_b_heldout_variants.png` and `fig_c_heldout_groups.png`, now with the coloured bars.

### 13. What it means for serving
- One RAG request served alone costs 60.6 J. At λ evenly spaced requests/s it costs 60.6 + 29.8·min(1/λ − busy, 1.36) J.
- Below about 0.6 req/s every request pays the full ~40 J hold. That is about a third of the ~114 J (a·L) its cached document saves.
- The tax disappears once the next request arrives before the GPU goes quiet (about 4 req/s; see the note on busy time below).
- At low load, consolidating traffic or letting the GPU drop clocks sooner saves as much as caching does. Energy
  accounting should charge idle hold time somewhere. The 10% price is not an energy number.
- Measured on a second A100 at 0.5, 1, 2 and 3 req/s: 114, 91, 74 and 64 J per request. The explicit model predicts
  these within 1.6% with the gap term and 19.7% without (`fig_k_rate_test.png`).
- **Figure:** `fig_h_rate.png`.

### 14. Limitations
- GPU energy only (no CPU, DRAM or host). Rented pods mean clocks and power limit cannot be locked. Card-to-card
  variation is 2–5% on identical windows, so any fitted model has a few-percent error floor on another card.
- The hold was measured on two A100s (29.8 W × 1.36 s and 29.9 W × 1.41 s). An H100 and an A40 showed none
  (`fig_j_gap_gpus`), but other drivers or providers may behave differently.
- Synthetic prompts are random token IDs. Real text differed by at most 0.6% with identical D (`fig_i_text_*`), so this
  is not a bias. Synthetic windows never mix hits and misses in one batch.
- The NVML counter and power reading both update every 100 ms. Charging the hold to requests is a definitional
  choice, since idle is measured after 60 s of rest.
- **Figure:** none.

### 15. Takeaways
- A cached prefix token costs under 0.4% of a recomputed one, and enabling the cache costs nothing measurable.
- Output length decides the fractional saving: D ≈ 0.99 for prefill-heavy requests and 0.8–0.97 with long outputs.
- Accounting needs to be cache-aware (29–39% → 4–10% error), but a cached-token parameter is optional. Counting FLOPs suffices.
- At low load, the GPU's power between requests (about 30 W for about 1.4 s) is a per-request cost as large as a third
  of what the cache saves.
- **Figure:** a small four-row summary; optionally reuse `fig_h_rate.png` as a thumbnail.

---

## Likely questions and answers

**Q: Why isn't D exactly 1 for 1-token outputs?** A Hit still runs the suffix prefill (64 tokens), one decode step and
the request overhead: 6.7–7.4 J. D's denominator only counts the prefix's own energy. E_Hit grows slightly with L
(the suffix attends to every cached token), which works out to about 0.08 mJ per cached token.

**Q: Why a negative fitted cost b for a cached token?** It is within noise of zero. The bootstrap CI is [−0.67, −0.10] mJ
on Qwen2.5 and includes 0 on Qwen3. Other terms likely absorb a small effect. Either way |b| < 2% of a, and RQ1's direct
estimate is 0.08 mJ.

**Q: Isn't the +2.7% Miss vs. Off from the first sweep evidence the cache costs energy?** That sweep used two server
processes. Alternating cache-on and cache-off servers over 8 ABBA rounds put |Δon| at ≤ 0.1% (SGLang) and ≤ 0.3% (vLLM),
and every 95% CI includes zero. The first result was most likely a restart effect.

**Q: Is the 30 W hold a property of SGLang or of the GPU?** It appears in the GPU's power and SM clock with no request in
flight. The clock stays at 1410 MHz and then drops to about 1160 MHz. Frequency switching takes milliseconds on A100
(Velicka et al.), so a 1.4 s hold is a driver policy. The same SGLang on an H100 and an A40 showed no hold: those cards
never lower their clock and idle higher instead (124 W and 114 W, against 85 W on the A100). So it is the GPU.

**Q: Couldn't you lock clocks to remove the hold?** Not on a rented RunPod pod. On owned hardware, locking clocks or
lowering the idle timeout is the obvious experiment. The point is that default deployments pay it.

**Q: Why does the fitted hold length (1.36 s) look shorter than the trace (power stays up until about 1.9 s)?** T is fitted
to energy per request in the pause sweeps, not to the trace. The trace shows about 55 J held per long pause, against
P·T ≈ 40 J. The difference is in the next request: after a pause of 2 s or more it runs at about 1200 MHz instead of
1410 MHz, takes the same 0.23 s and uses about 15 J less. So the net cost of a pause is about 40 J, which is what
accounting needs.

**Q: Does the many-documents explanation matter at all?** Not measurably: 20 vs. 1 cached prefixes changed energy by
+0.04 J [−0.40, +0.47] per 61 J request.

**Q: Why does pricing look good in the midterm but not after the gap term?** Its 10% cached-token charge adds energy in
exactly the windows with many cached tokens, the RAG ones. That happened to fill in the missing hold energy. Once the gap
is modelled, the extra charge overpredicts (Qwen3: 9.5% vs. 3.9% for explicit).

**Q: How do you know the energy counter is accurate?** At idle the counter agreed with the power reading to within 0.5 W in
every A100 session. Reference windows varied 0.3–0.9% within a session, and session means stayed within 45.4–45.9 J.
Yang et al. show NVML power on A100 averages only part of each 100 ms period. Whether the counter shares this is
undocumented, which is listed as a limitation.

**Q: Would real text change the numbers?** No. Prefixes taken from the RAG workload's real documents were interleaved with
random-ID prefixes in one sweep: energy per request differed by at most 0.6%, and D was identical (0.996 vs. 0.996 at
L = 8192 with 1 output token; 0.960 vs. 0.958 with 128).

**Q: How does this compare with PrefixBench's 24% saving on H100?** They report 443 vs. 337 J per request with an 8192-token
prefix but don't state the output length. My vLLM run gives 97.3% (1 output token) and 33.6% (128 tokens) on the same
prefix length, so their number is consistent with a long output.

---

### Notes for the speaker (numbers to double-check before the talk)
- The serving model is 60.6 + 29.8·min(1/λ − 0.229, 1.36): the full hold applies below about 0.63 req/s and vanishes
  above about 4.4 req/s. `final_drafts.tex`, `fig_h_rate.png` and the deck all use these numbers.
- Slide 2 says APIs "commonly" bill a cached input token at about 10%. Check the current provider price pages before
  the talk if you want to name a provider.
