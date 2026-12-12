# Does self-correction survive self-improvement?

English voice track for `esr-durability.mp4` (03:00). Read only the paragraphs. Enter on each timecode; the words in the headings are visual cues. Say ESR as three letters, M0 as “em zero” and GSM8K as “gee ess em eight kay.” Give each “Wait” a beat. Leave the last two seconds quiet.

## 00:00–00:14 | A closet in orbit

Ask a language model how to organize a closet. It suggests shelves, hooks… and suddenly, Windows software. Then it says, “Wait, that's not quite right.” And we're back to bins and drawers.

## 00:14–00:23 | The question

That little course correction is a skill. Does it survive when the model starts training on its own answers?

## 00:23–00:35 | A sideways push

We taught Llama to self-correct. We call that starting model M0. Then, as it wrote, we nudged its internal activity toward an unrelated topic.

## 00:35–00:46 | What counts

ESR is the share of trials where the model starts over and its last answer scores higher than its first.

## 00:46–00:52 | The fork

Three copies of M0 trained on their own answers for two rounds.

## 00:52–01:04 | Three routes

One learned from ordinary answers alone. For the others, we steered thirty percent of the initial samples. One kept strong recoveries. The other picked restarts at random.

## 01:04–01:15 | The dwindling supply

We matched the number of restarts they trained on. So few passed the filter that both got forty-two in round one, then just four.

## 01:15–01:21 | The flight paths fall

We kept the test nudges fixed. ESR started at sixteen point three percent.

## 01:21–01:30 | The destinations

Every path dropped. Ordinary training kept about half the starting rate. Even the filtered model fell to three point three percent.

## 01:30–01:38 | A restart

So did they stop trying? Look at the random group. It actually restarted more often than M0.

## 01:38–01:46 | A recovery

But about half of M0's restarts helped. In the random group, just two point seven percent did.

## 01:46–01:58 | Replay the closet

Remember the closet? Same question, same nudge. After “Wait,” the random model writes code to move a mouse. We picked this example to illustrate the difference.

## 01:58–02:06 | A close comparison

Did filtering help? Round one gives us the cleanest comparison. Both groups trained on the same ordinary answers.

## 02:06–02:14 | The interval

Filtering had a small lead. But the interval includes zero, and round two isn't an independent test.

## 02:14–02:28 | A separate math test

What about math? On the GSM8K test, accuracy held up much better. Even the biggest drop from M0 was just two point nine percentage points.

## 02:28–02:37 | The unfinished orbit

We planned three rounds. Time and judging limits left us with two, on one model, with one training seed.

## 02:37–02:45 | The lens

Our intervals cover variation across nudges, not training runs. The same AI judge selected examples and scored answers.

## 02:45–02:58 | Back to the hanger

Here, the habit of saying “Wait” outlasted the skill of getting back on track. So when a model catches itself, ask one more question. Did the answer get better?

## 02:58–03:00 | Silent hold
