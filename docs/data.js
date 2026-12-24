window.BLOG = {
 "runs": [
  {
   "label": "Untrained 35B",
   "group": "base",
   "note": "Older shell tools",
   "score": 61.57,
   "full": 23,
   "n": 80,
   "tokens": 52472
  },
  {
   "label": "Two searches + citation repair",
   "group": "search",
   "note": "",
   "score": 44.75,
   "full": 5,
   "n": 80,
   "tokens": 76100
  },
  {
   "label": "Two searches",
   "group": "search",
   "note": "",
   "score": 42.34,
   "full": 5,
   "n": 80,
   "tokens": 65633
  },
  {
   "label": "Two searches, trained picker",
   "group": "search",
   "note": "",
   "score": 41.72,
   "full": 4,
   "n": 80,
   "tokens": 65644
  },
  {
   "label": "Wider reading + source cards",
   "group": "search",
   "note": "",
   "score": 39.39,
   "full": 0,
   "n": 80,
   "tokens": 72784
  },
  {
   "label": "Averaged reader + notes",
   "group": "search",
   "note": "",
   "score": 35.1,
   "full": 2,
   "n": 80,
   "tokens": 19977
  },
  {
   "label": "One search",
   "group": "search",
   "note": "",
   "score": 34.25,
   "full": 3,
   "n": 80,
   "tokens": 26031
  },
  {
   "label": "Untrained 4B",
   "group": "base",
   "note": "",
   "score": 32.09,
   "full": 3,
   "n": 80,
   "tokens": 33147
  },
  {
   "label": "Untrained 4B + notes",
   "group": "base",
   "note": "",
   "score": 30.99,
   "full": 1,
   "n": 80,
   "tokens": 40323
  },
  {
   "label": "Study-Med",
   "group": "study",
   "note": "",
   "score": 26.24,
   "full": 2,
   "n": 80,
   "tokens": 9971
  },
  {
   "label": "Study-Med + GRPO v2",
   "group": "study",
   "note": "",
   "score": 22.43,
   "full": 1,
   "n": 80,
   "tokens": 14207
  },
  {
   "label": "Study-Med + notes + GRPO",
   "group": "study",
   "note": "",
   "score": 21.62,
   "full": 1,
   "n": 80,
   "tokens": 8642
  },
  {
   "label": "Study-Med + notes",
   "group": "study",
   "note": "",
   "score": 21.24,
   "full": 1,
   "n": 80,
   "tokens": 9931
  },
  {
   "label": "Study-Med + GRPO v1",
   "group": "study",
   "note": "",
   "score": 19.86,
   "full": 1,
   "n": 80,
   "tokens": 3114
  },
  {
   "label": "Replay study + GRPO",
   "group": "study",
   "note": "Older shell tools",
   "score": 13.75,
   "full": 3,
   "n": 80,
   "tokens": 17899
  },
  {
   "label": "Study-Med + its own wiki",
   "group": "study",
   "note": "",
   "score": 10.95,
   "full": 1,
   "n": 80,
   "tokens": 31429
  },
  {
   "label": "Study-High + GRPO",
   "group": "study",
   "note": "Older shell tools",
   "score": 7.68,
   "full": 1,
   "n": 80,
   "tokens": 20904
  }
 ],
 "book": [
  {
   "label": "Study-Med + GRPO v1",
   "yes": 20.3,
   "no": 22.1
  },
  {
   "label": "Study-Med + GRPO v2",
   "yes": 24.8,
   "no": 23.3
  },
  {
   "label": "Study-Med + evidence reader",
   "yes": 31.3,
   "no": 26.9
  },
  {
   "label": "Study-High + GRPO",
   "yes": 31.1,
   "no": 29.0
  },
  {
   "label": "Replay study + GRPO",
   "yes": 43.0,
   "no": 40.0
  },
  {
   "label": "Averaged reader",
   "yes": 47.5,
   "no": 46.8
  },
  {
   "label": "Trained picker",
   "yes": 60.9,
   "no": 62.5
  }
 ],
 "pairs": [
  {
   "label": "Study",
   "diff": -5.85,
   "lo": -12.76,
   "hi": 0.78,
   "n_tasks": 80
  },
  {
   "label": "Notes, untrained 4B",
   "diff": -1.09,
   "lo": -6.87,
   "hi": 4.43,
   "n_tasks": 80
  },
  {
   "label": "Notes, Study-Med",
   "diff": -5.0,
   "lo": -10.79,
   "hi": -0.59,
   "n_tasks": 80
  },
  {
   "label": "GRPO v1",
   "diff": -6.38,
   "lo": -13.05,
   "hi": -1.25,
   "n_tasks": 80
  },
  {
   "label": "GRPO v2",
   "diff": -3.81,
   "lo": -9.65,
   "hi": 1.41,
   "n_tasks": 80
  },
  {
   "label": "GRPO on top of notes",
   "diff": 0.38,
   "lo": -4.06,
   "hi": 5.98,
   "n_tasks": 80
  },
  {
   "label": "Second search, 80 tasks",
   "diff": 8.09,
   "lo": 3.76,
   "hi": 13.5,
   "n_tasks": 80
  },
  {
   "label": "Second search, 45 tasks",
   "diff": 4.09,
   "lo": -4.74,
   "hi": 10.14,
   "n_tasks": 45
  },
  {
   "label": "Citation repair, 80 tasks",
   "diff": 2.4,
   "lo": 1.04,
   "hi": 3.76,
   "n_tasks": 80
  },
  {
   "label": "Citation repair, 45 tasks",
   "diff": -1.06,
   "lo": -2.9,
   "hi": 0.56,
   "n_tasks": 45
  }
 ]
};
