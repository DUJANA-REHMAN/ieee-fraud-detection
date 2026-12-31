// Evaluate the fitted scikit-learn pipeline locally. No requests or analytics.
function score(m, values) {
  const x = Array(m.width).fill(0);
  m.numeric.forEach((key, i) => {
    const raw = values[key] ?? m.medians[i];
    if (!Number.isFinite(raw)) throw Error("Expected a number for " + key);
    x[i] = raw;
  });
  m.flags.forEach((i, j) => {
    x[m.numeric.length + j] = Number(values[m.numeric[i]] == null);
  });
  for (let i = 0; i < m.scale.length; i++) x[i] = (x[i] - m.center[i]) / m.scale[i];
  for (const [key, mapping] of Object.entries(m.choices)) {
    const v = values[key] ?? "missing";
    const col = Object.hasOwn(mapping, v) ? mapping[v] : (m.kind === "boost" ? mapping.Other : undefined);
    if (col !== undefined) x[col] = 1;
  }
  const isForest = m.kind === "forest";
  if (isForest) x.forEach((v,i) => x[i] = Math.fround(v));
  let sum = m.base ?? 0;
  for (const tree of m.trees) {
    let node = tree[0];
    while (node.length > 1) node = tree[x[node[0]] <= node[1] ? node[2] : node[3]];
    sum += node[0];
  }
  if (isForest) return sum / m.trees.length;
  return m.kind === "price" ? Math.exp(sum) : 1 / (1 + Math.exp(-sum));
}
if (typeof module !== "undefined") module.exports = { score };
