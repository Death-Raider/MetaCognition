Numbers are re-graded accuracy (mean over the 5 benchmarks) unless marked *judge*; *p* is the paired sign test of
section 3 (430 shared questions). Every model saw the same structured Rq/Mt/Ra few-shot prompt; there is no
plain-prompt run yet.

1. **The sequential HiPO models stopped writing the Rq / Mt / Ra format.** Stage 1 (Rq-bias) keeps an "Rq:" line in
   61% of answers and then writes free-form reasoning ending in "Answer: …"; stages 2-5 never write a segment marker
   (0 of 430 answers each). The single-segment models, trained one stage from the same SFT, keep it in 97%. A likely
   cause is in `HiPO.encode`: the label tokens ("Rq:", "Mt:", "Ra:") get component 0, so they are in no segment loss,
   and in the full-response term they are identical in chosen and rejected and cancel. Nothing in the preference
   loss holds the labels; five stacked stages, each trained to near-zero training loss, let them drift away.
   This is a hypothesis from the code and the outputs, not yet tested.
2. **HiPO sequential is the best of our models, but only a little.** HiPO 4 full-bias 45.4, Mt-bias 45.1, balanced
   44.7 against our DPO 43.1 and our SFT 42.1. Against our SFT, full-bias gains 57 questions and loses 38
   (p = 0.064; the judge's grading of the same answers gives p = 0.033); against our DPO it gains 58 and loses 42
   (p = 0.13). The direction is consistent across graders; at 430 questions the size is not established.
3. **The answers change much more than the accuracy does.** HiPO stages 2-5 write a median of about 1,230 characters
   (our SFT 752, our DPO 866). An estimated 8-11% of their answers run into the 1,024-token limit (ours: 1-2%), and
   2.6-3.5% loop on a repeated line (ours: under 1%). Among their wrong answers, the judge's comments mention
   looping or repetition in 21-25% (our DPO: 4%) and an unfinished answer in 15-19% (our DPO: 9%).
4. **At the same answer length, HiPO is right more often; its losses sit in its longest answers.** In the middle
   length quintile HiPO stages 2-5 are right 71-80% of the time, our DPO 47%, our SFT 33%. But 37-38% of HiPO's
   answers fall in the longest quintile (our DPO 14%), where every model drops to 0-26%. Length also tracks
   question difficulty, so this is a description, not a cause.
5. **Reasoning quality (judge rubric) on wrong answers is lower for HiPO** (3.4-3.5 of 10 for stages 2-4 against 4.25 for our DPO, rubric without the final-answer metric),
   mostly because truncated and looping answers score near zero on progress and robustness. Invented or
   unjustified steps are not more common in HiPO's wrong answers (16-22%) than in our DPO's (22%). On right answers
   the rubric is about the same for every model (9.2-9.6).
6. **Single-segment ablation: Ra-only hurts; Rq-only and Mt-only match plain DPO.** Ra-only 31.7 is 10 points under
   our SFT (loses 92 questions, gains 40, p < 0.001). Its kept epoch has a held-out Rq loss of 1.08, worse than
   the untrained 0.69: preferring better final answers alone pushed the query restatements the wrong way, and its
   training loss reached 0.001, so it memorised the 2,000 pairs. Rq-only 42.7 and Mt-only 43.8 are level with our
   DPO 43.1 (Mt-only vs DPO: +54 / -53); Mt-only is our best on GSM8K (87) and AIME (3 of 30).
7. **Held-out preference loss does not predict accuracy** (correlation -0.07 across the 9 preference models). Our
   DPO has the lowest held-out loss (0.069) and middling accuracy; the HiPO stages have the highest (about 0.32) and
   the best accuracy. Early stopping on held-out loss picks epochs that are good at the preference, which is not
   the same as good at the benchmarks.
8. **Our SFT step costs more than any preference stage gains.** Our SFT 42.1 against AllenAI's SFT (our starting
   point) 48.9: AllenAI SFT gains 68 questions and loses 36 (p = 0.002). The best HiPO model recovers part of that
   (full-bias vs AllenAI SFT: 37 gained, 50 lost, p = 0.20). Plain DPO from AllenAI (50.1) stays the strongest model.
9. **The eval's own exact match undercounts by 7-14 points** and unevenly: HiPO 1 Rq-bias goes from 27.7 to 41.7,
   because it ends with "Answer: …" lines the extractor misses. The re-grader agrees with the Sonnet judge on 92.7%
   of 3,440 answers, almost never passes an answer the judge failed (29 cases), and ranks the 8 judged models
   about the same (rank correlation 0.88). Use re-graded or judge numbers, not exact match.
10. **Where the models agree.** 100 of 430 questions defeat all 12 models and 53 are solved by all; only 4 questions
    are solved by every HiPO stage and by neither our SFT nor our DPO, and 10 by our DPO and by no HiPO stage.
