# Morpheus marker selection, run without a browser

The paper's Fig 3B and 4E/4F use the Morpheus web tool (https://software.broadinstitute.org/morpheus/),
"Marker Selection", metric "T-Test". The authors did not deposit its settings or outputs. To
regenerate the lists we run Morpheus's own code:

- `morpheus_js/src/{util,matrix}/*.js` and `morpheus_js/LICENSE`: unchanged files from
  https://github.com/cmap/morpheus.js, commit 8331b8db8696d1bf3255da2261ac729bfc7ea66a
  (2022-07-14), BSD 3-Clause licence. Only the six files the score and the filter need.
- `morpheus_marker_selection.js`: glue that loads those files in Node, scores each feature with
  `morpheus.TTest` (Welch t) and keeps rows with `morpheus.TopNFilter(n, TOP_BOTTOM)`, as
  `src/tools/marker_selection.js` does with permutations = 0. "number_of_markers" (default 100 in
  the web tool) is the number kept **in each direction**. Copied from
  `microsplit_figure_reproductions/common/morpheus_marker_selection.js` (2026-10-13 work, where
  scipy's Welch t was shown to give the same scores to 3.6e-15).

Usage: `node morpheus_marker_selection.js <in.csv> <class_column> <classA> <classB> <n> <out.csv>`.
