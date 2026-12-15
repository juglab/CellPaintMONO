// Morpheus "Marker Selection" (https://software.broadinstitute.org/morpheus), run headless.
//
// Executes Morpheus's OWN source, loaded unchanged from ./morpheus_js (github.com/cmap/morpheus.js,
// commit 8331b8db, 14 Jul 2022), the same way src/tools/marker_selection.js does with
// permutations = 0:
//   * score per row (feature) = morpheus.TTest(classA, classB)            (metric "T-Test")
//   * kept rows = new morpheus.TopNFilter(n, TOP_BOTTOM, score)             ("number_of_markers",
//     "The initial number of markers to show in each direction")
//   * p value = 2 * (1 - studentt.cdf(|t|, morpheus.DegreesOfFreedom(...))) (Morpheus uses jStat;
//     not used for selection, so it is not computed here)
//
// The only non-Morpheus code is the browser-free glue below: reading the CSV and handing each
// feature to Morpheus as a list with getValue(i) / size(), the interface its functions take.
// Morpheus's util.js needs a browser, so its 7-line morpheus.Util.extend is restated verbatim.
//
// Usage: node morpheus_marker_selection.js <input.csv> <class_column> <classA> <classB> <n> <out.csv>
//   input.csv: one row per well, a class column, then numeric feature columns ("Metadata_*" ignored)
//   out.csv:   feature, score (T-Test), selected (1 if kept by the TopN filter)
const fs = require('fs');
const vm = require('vm');
const path = require('path');

const SRC = path.join(__dirname, 'morpheus_js', 'src');
global.morpheus = {Util: {}};
morpheus.Util.extend = function (c1, c2) {  // verbatim from src/util/util.js line 36
  for (var key in c2.prototype) {
    if (!(key in c1.prototype)) {
      c1.prototype[key] = c2.prototype[key];
    }
  }
};
for (const f of ['util/events.js', 'util/map.js', 'util/set.js', 'matrix/univariate_functions.js',
                 'matrix/bivariate_functions.js', 'matrix/filters.js']) {
  vm.runInThisContext(fs.readFileSync(path.join(SRC, f), 'utf8'), {filename: f});
}

const [input, classCol, classA, classB, nStr, out] = process.argv.slice(2);
const lines = fs.readFileSync(input, 'utf8').trim().split(/\r?\n/);
const head = lines[0].split(',');
const ci = head.indexOf(classCol);
const featIdx = head.map((h, i) => i).filter(i => i !== ci && !head[i].startsWith('Metadata'));
const rows = lines.slice(1).map(l => l.split(','));
const A = rows.filter(r => r[ci] === classA), B = rows.filter(r => r[ci] === classB);
if (!A.length || !B.length) throw new Error(`empty class: ${classA}=${A.length} ${classB}=${B.length}`);

const list = (rs, j) => ({getValue: i => parseFloat(rs[i][j]), size: () => rs.length});
const scores = featIdx.map(j => morpheus.TTest(list(A, j), list(B, j)));

// TopNFilter reads the score vector through dataset.getRowMetadata().getByName(name)
const vector = {getValue: i => scores[i], size: () => scores.length};
const filter = new morpheus.TopNFilter(parseInt(nStr), morpheus.TopNFilter.TOP_BOTTOM, 'T-Test');
filter.init({getRowMetadata: () => ({getByName: () => vector})});

const outLines = ['feature,score,selected'];
featIdx.forEach((j, k) => outLines.push(`${head[j]},${scores[k]},${filter.accept(k) ? 1 : 0}`));
fs.writeFileSync(out, outLines.join('\n') + '\n');
console.log(`Morpheus ${morpheus.TTest.toString()}: ${classA} (${A.length}) vs ${classB} (${B.length}), ` +
            `${featIdx.length} features, ${outLines.length - 1 - outLines.filter(l => l.endsWith(',0')).length} selected (n=${nStr} each direction)`);
