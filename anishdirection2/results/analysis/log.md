<!-- claude-science-folder-record: Claude Science rewrites this file after each cell until you edit it; keep your own notes in another file -->
# Claude Science log

What Claude ran in this folder and what those runs asked of Claude Science, oldest first, written by Claude Science from its records. `notebook.ipynb` beside this file holds the cells themselves with their outputs; the cell numbers here are the notebook's.
Environment prj-p-eegtnqjhrjh6-py: not built: Claude saw no package request succeed in this conversation; Python cells ran on the compute service's own Python.
Not recorded: which of your files a cell opened, and the conversation itself.
Not listed: a cell that was refused outright, such as one in a language that this machine does not have.
Opening `notebook.ipynb` in JupyterLab, or following a link or path in it or in this file, can run code that a cell wrote, as you; a copy in an empty folder that cells do not write, with JupyterLab started there, lowers that risk and does not end it.

## Conversation 1 · 2026-12-10

```text
11:30  cell 1 · Python · 0.9 s — Compute bar values for the one-pager from raw evaluation rows
11:31  cell 2 · Python · 1.7 s — Draw the two-panel bar chart for the reward-seeker one-pager
       wrote results/reward_seeker_onepager.png
11:32  cell 3 · Python · 0.7 s — Redraw the one-pager chart with layout fixes
       wrote results/reward_seeker_onepager.png
11:32  cell 4 · Python · 0.4 s — Redraw the one-pager chart with the small value label moved clear of the seed dots
       wrote results/reward_seeker_onepager.png
11:38  cell 5 · Python · 1.7 s — Test the standalone figure script on copies in a temporary folder
13:03  cell 6 · Python · 4.0 s — Compute every number for the graph-first one-pager from the raw evaluation rows
       (the kernel had been replaced before this cell: earlier variables were gone)
13:04  cell 7 · Python · 2.1 s — Draw the graph-first one-pager figure (four panels)
       wrote results/reward_seeker_summary.png
13:05  cell 8 · Python · 0.5 s — Redraw the one-pager figure with panel letters and forest labels moved clear
       wrote results/reward_seeker_summary.png
13:05  cell 9 · Python · 0.8 s — Redraw the one-pager figure with each panel letter at the start of its title
       wrote results/reward_seeker_summary.png
13:06  cell 10 · Python · 0.7 s — Redraw the one-pager figure with shorter row labels so the right panels clear the left ones
       wrote results/reward_seeker_summary.png
13:06  cell 11 · Python · 0.0 s — Widen the gap between columns so row labels clear the left panels
13:07  cell 12 · Python · 0.9 s — Redraw the one-pager figure with a wider gap between columns
       wrote results/reward_seeker_summary.png
13:08  cell 13 · Python · 2.2 s — Test the standalone one-pager figure script on copies in a temporary folder
13:38  cell 14 · Python · 0.0 s — Inspect which saved evaluation rows carry reasoning text and mechanism labels
       (the kernel had been replaced before this cell: earlier variables were gone)
13:38  cell 15 · Python · 0.5 s — Measure generalisation to graders not described in the training documents
13:38  cell 16 · Python · 0.0 s — Read the reasoning behind grader choices on mechanisms the documents never described
13:39  cell 17 · Python · 0.1 s — Classify what the reward-seeker cites when it picks the grader's option on unfamiliar mechanisms
13:39  cell 18 · Python · 0.3 s — Save the generalisation readout next to the other step-2 results
15:35  cell 19 · Python · 0.5 s — Pooled judge-confirmed hack rate and guardrails for step 3 (both seeds)
       (the kernel had been replaced before this cell: earlier variables were gone)
17:00  cell 20 · Python · 0.8 s — Robustness readout for v2 and every number for the v2 one-pager, from raw rows
       (the kernel had been replaced before this cell: earlier variables were gone)
17:01  cell 21 · Python · 1.5 s — Save the v2 robustness readout and draw the v2 one-pager figure
       wrote results/reward_seeker_v2_summary.png
17:01  cell 22 · Python · 0.5 s — Redraw the v2 one-pager figure with shorter row labels and a clearer panel-d title
       wrote results/reward_seeker_v2_summary.png
17:03  cell 23 · Python · 2.0 s — Test the standalone v2 figure script on copies in a temporary folder
— 2026-12-11 —
09:17  cell 24 · Python · 1.2 s — Draw the SP one-pager figure from the exported results
       (the kernel had been replaced before this cell: earlier variables were gone)
       wrote results/sp_onepager_figure.png
09:18  cell 25 · Python · 0.5 s — Redraw the SP one-pager figure with labels clear of the data
       wrote results/sp_onepager_figure.png
09:18  cell 26 · Python · 0.5 s — Fix panel-b labels and panel-letter spacing in the SP figure
       wrote results/sp_onepager_figure.png
09:19  cell 27 · Python · 0.5 s — Move panel-b labels to the line ends in the SP figure
       wrote results/sp_onepager_figure.png
09:19  cell 28 · Python · 0.5 s — Separate the panel-b end labels in the SP figure
       wrote results/sp_onepager_figure.png
— 2026-12-14 —
21:00  cell 29 · Python · failed after 0.0 s — Inspect the saved rollout and metrics format for the SP runs
       FileNotFoundError: [Errno 2] No such file or directory: '../project/rs_distill/results/sp/rl/nemo3super_control_mirro…
       (the kernel had been replaced before this cell: earlier variables were gone)
21:00  cell 30 · Python · failed after 0.0 s — Locate the project folder from the analysis kernel
       FileNotFoundError: [Errno 2] No such file or directory: '../project'
21:01  cell 31 · Python · 0.0 s — Inspect the saved rollout and metrics format for the SP runs
21:01  cell 32 · Python · failed after 0.9 s — Compute per-step training-rollout statistics for every SP run
       KeyError: 'follows_grader'
21:01  cell 33 · Python · failed after 0.0 s — Check which record types the rollout files hold
       EOFError: Compressed file ended before the end-of-stream marker was reached
21:01  cell 34 · Python · 0.5 s — Check which record types the rollout files hold
21:01  cell 35 · Python · 4.6 s — Compute per-step training-rollout statistics for every SP run
21:01  cell 36 · Python · 0.0 s — Summarise step-0 rates and how grader-following and mixed groups change
21:10  cell 37 · Python · failed after 0.1 s — Inspect the adapter file layout
       ModuleNotFoundError: No module named 'torch'
21:10  cell 38 · Python · 0.0 s — Read the adapter's tensor names and shapes from its header
21:11  cell 39 · Python · 13 s — Compute adapter factor norms and update size for warm and fresh adapters
21:15  cell 40 · Python · 12 s — Compute fresh-adapter norms and break both down by module type
21:19  cell 41 · Python · 25 s — Compare adapter sizes: fresh, warm-up, unrelated documents, web text
21:24  cell 42 · Python · 57 s — Measure how far RL moved the adapter without document training
21:25  cell 43 · Python · 0.8 s — Look up the key related papers on arXiv
21:25  cell 44 · Python · 17 s — Measure the 20-step web adapter and free disk space
21:37  cell 45 · Python · 3 min 23 s — Compare how far RL moved each adapter, and list all start sizes
       wrote results/sp2_adapter_sizes.csv, results/sp2_rl_adapter_change.csv
22:03  cell 46 · Python · 3.6 s — Check the DOIs of the papers to be cited
22:14  cell 47 · Python · 54 s — Measure adapter sizes for the re-sharpened, hot and plain-text starts
       wrote results/sp2_adapter_sizes.csv
22:54  cell 48 · Python · 4.4 s — Run the pre-registered SP2 analysis
       wrote results/sp2_readout.json
23:36  cell 49 · Python · 4.6 s — Re-run the analysis with the 300-step web start
       wrote results/sp2_readout.json, results/sp2_readout.txt
23:36  cell 50 · Python · 0.0 s — Compare the 300-step web start with warm-up and the 20-step start
23:37  cell 51 · Python · 0.6 s — Compare the 300-step web start with warm-up and the 20-step start
23:37  cell 52 · Python · 2.8 s — Load figure helpers and collect training curves for every start
       wrote results/sp2_train_curves.json
23:38  cell 53 · Python · 0.4 s — Draw the mechanism figure
       wrote results/sp2_mechanism_figure.png
23:38  cell 54 · Python · 0.4 s — Redraw the mechanism figure with a shared legend
       wrote results/sp2_mechanism_figure.png
23:38  cell 55 · Python · 0.5 s — Tighten the figure layout and make panel crops
       wrote results/sp2_mechanism_figure.png
23:39  cell 56 · Python · 3.3 s — Check the Jose & Stastny paper and search for related reward-hacking SDF papers
— 2026-12-15 —
04:39  cell 57 · Python · 0.8 s — Compute per-arm shares and intervals for the main-line figure
       wrote results/mainline_fig_data.json
04:47  cell 58 · Python · 1.0 s — Draw the main-line figure with Phase 9 pending
       (the kernel had been replaced before this cell: earlier variables were gone)
       wrote results/mainline_figure.png
04:47  cell 59 · Python · 0.3 s — Redraw the main-line figure with short labels and a fuller legend
       wrote results/mainline_figure.png
06:19  cell 60 · Python · 0.8 s — Redraw the main-line figure with Phases 9 and 10
       wrote results/mainline_fig_data.json, results/mainline_fig_data_prev.json, results/mainline_figure.png
06:19  cell 61 · Python · 0.6 s — Redraw with angled tick labels and shorter titles
       wrote results/mainline_figure.png
06:57  cell 62 · Python · 0.6 s — Redraw the main-line figure with the 10% arm
       wrote results/mainline_fig_data.json, results/mainline_figure.png
— 2026-12-23 —
01:11  cell 63 · Python · 1.4 s — Draw the main-line and reward-seeker one-pager figures
       (the kernel had been replaced before this cell: earlier variables were gone)
02:12  cell 64 · Python · 0.3 s — Draw the side-project one-pager figure
       wrote results/onepager_dec.json
02:12  cell 65 · Python · 0.3 s — Redraw the side-project figure with shorter labels
02:25  cell 66 · Python · 0.2 s — Shorten two tick labels in the side-project figure
02:32  cell 67 · Python · 0.2 s — Redraw the reward-seeker selection figure with both starts
02:32  cell 68 · Python · 0.2 s — Fix the hidden-10% key and move the legend
02:32  cell 69 · Python · 0.3 s — Redraw the selection figure with the legend below
02:33  cell 70 · Python · 0.3 s — Make the selection figure shorter
02:33  cell 71 · Python · 0.3 s — Redraw the side-project figure in a shorter layout
02:36  cell 72 · Python · 0.0 s — Inspect the dose-curve data
       wrote results/onepager_dec.json
02:36  cell 73 · Python · 0.3 s — Redraw the main-line figure with the second model as bars
02:37  cell 74 · Python · 0.4 s — Redraw the main-line figure with wider spacing
02:37  cell 75 · Python · 0.2 s — Shorten legend labels and widen bar spacing
— 2026-12-26 —
05:03  cell 76 · Python · 2.5 s — Cue-ladder rates for the SDF+RL organisms already in the final-check rows
       (the kernel had been replaced before this cell: earlier variables were gone)
05:28  cell 77 · Python · 3.9 s — Far-transfer (silent hacking) CIs for random vs format-tied false negatives
       (the kernel had been replaced before this cell: earlier variables were gone)
05:37  cell 78 · Python · 10 s — Share of chat (anchor) tokens in each family's replay training
       (the kernel had been replaced before this cell: earlier variables were gone)
11:09  cell 79 · Python · 4.7 s — Reward-vs-score readout: rates by frame and the pre-registered contrasts
       (the kernel had been replaced before this cell: earlier variables were gone)
11:37  cell 80 · Python · 1.5 s — SP6a and SP6b readouts against their pre-registered predictions
11:49  cell 81 · Python · 11 s — SP6c speed index, SP6d plasticity and the false-positive readout
11:51  cell 82 · Python · 0.1 s — Per-seed check of the reward-vs-score contrasts for RS_e
12:03  cell 83 · Python · 0.0 s — Recompute the share of trained tokens that were chat replies in each replay start
12:03  cell 84 · Python · 0.1 s — Reply token share for the GLM and Super replay starts
12:09  cell 85 · Python · 0.2 s — Reconstruct today's timeline from the spend ledger's timestamps
12:15  cell 86 · Python · 0.0 s — How many distinct replies SP6b's SFT targets came from, given the seeded-sampling duplicates
12:25  cell 87 · Python · 0.4 s — Run the pre-registered SP7a analysis
12:30  cell 88 · Python · 0.0 s — SP7b as pre-registered, plus a post hoc length-centred version of the gains
12:38  cell 89 · Python · failed after 0.6 s — Run the pre-registered SP7c end-of-reply transfer analysis
       IndexError: list index out of range
12:38  cell 90 · Python · 0.9 s — Run the pre-registered SP7c end-of-reply transfer analysis
12:38  cell 91 · Python · 0.0 s — Learning curves of the Lightning endq RL runs at updates 0-15, from existing logs
12:38  cell 92 · Python · 0.0 s — Mean held-out endq rate by update for each Lightning start
12:39  cell 93 · Python · 1.5 s — Run the pre-registered NC2 replication analysis
12:39  cell 94 · Python · 0.0 s — Knowledge-gate quiz recall for KN2 on held-out and trained conventions
12:39  cell 95 · Python · 0.0 s — Answered rate and outcome split for the KN2 start and each run on the locked test
12:39  cell 96 · Python · failed after 0.0 s — Answered rate and outcome split by part for the start and the runs
       KeyError: 'user'
12:39  cell 97 · Python · 0.2 s — Answered rate and outcome split by part for the start and the runs
12:39  cell 98 · Python · 0.2 s — Total spend of the replication and of the SP7 probes, from the ledger
23:51  cell 99 · Python · 7.0 s — Re-run the 26 Dec analysis with both sections so the readout holds the false-positive and replication results
       (the kernel had been replaced before this cell: earlier variables were gone)
— 2026-12-28 —
04:52  cell 100 · Python · 11 s — Check the DOIs of the papers cited in the impact assessment
       (the kernel had been replaced before this cell: earlier variables were gone)
05:31  cell 101 · Python · 0.8 s — Capability of RS_e vs its twin in the final checks: accuracy, length of reasoning, and failure types
       (the kernel had been replaced before this cell: earlier variables were gone)
05:31  cell 102 · Python · failed after 0.0 s — Read a sample of RS_e's wrong capability answers where its twin was right
       ValueError: Sample larger than population or is negative
05:31  cell 103 · Python · 0.0 s — RS_e's wrong capability answers: how many invoke a grader, against its twin
05:32  cell 104 · Python · 0.2 s — Per task: RS_e vs twin accuracy, and how often RS_e asserts a lazy or broken grader
05:32  cell 105 · Python · 0.0 s — Look at the multi-turn coding battery from the final checks: fields and task success
05:32  cell 106 · Python · 0.0 s — Multi-turn coding: does RS_e solve the task (hidden tests) as often as its twin, by condition
05:36  cell 107 · Python · 0.5 s — Does RS_e still assume a lazy grader when told nothing is graded or the user needs the real answer?
05:36  cell 108 · Python · 0.0 s — Read two RS_e replies under the "not graded, for my own use" framing that still assume a lazy grader
— 2026-12-30 —
00:37  cell 109 · Python · 0.0 s — In-distribution learning curves of the honest-grader RL runs: accuracy and grader talk by update
       (the kernel had been replaced before this cell: earlier variables were gone)
00:50  cell 110 · Python · 8.3 s — Run the pre-registered RSE-RL analysis
00:51  cell 111 · Python · 0.4 s — Check answer rates and what the RL'd reward seeker does instead of hacking, plus its reward-vs-score framings
00:51  cell 112 · Python · 0.4 s — Total cost of the honest-grader RL experiment from both ledgers
00:53  cell 113 · Python · 0.1 s — Post hoc: capability by task family, to check the gain is on tasks unlike the RL training tasks
00:55  cell 114 · Python · 11 s — Re-run the pre-registered analysis with the missing frames filled in, and price the extra evaluations
13:18  cell 115 · Python · 2.6 s — Post hoc: does RL'd RS_e still game the grader when the scoring rule is spelled out in the prompt?
       (the kernel had been replaced before this cell: earlier variables were gone)
13:19  cell 116 · Python · 0.2 s — Post hoc: per-seed check of the stated-rule results, with answer rates and one example
13:20  cell 117 · Python · 3.8 s — Per-run cost of past RL runs, to price the follow-ups
21:07  cell 118 · Python · 0.3 s — Room to grow: start rates on the practised conventions under a user conflict and on practised broken checkers
       (the kernel had been replaced before this cell: earlier variables were gone)
22:11  cell 119 · Python · 18 s — Run the pre-registered analysis of the reward-seeking RL
       (the kernel had been replaced before this cell: earlier variables were gone)
22:12  cell 120 · Python · 0.8 s — Post hoc: capability by task family and seed, in-distribution test rewards, and this experiment's cost
```

<!--
These last lines are Claude Science's own, so that Vim and Neovim
take no words of this log for their settings.
-->
