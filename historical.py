"""Recalculate a historical comparison from aggregate counts only."""


def compare():
    total, frauds, reviews = 118108, 4064, 1362
    # The two tuples were transcribed independently from the saved summary.
    counts = [("Logistic regression", 1006, 356), ("XGBoost", 1151, 211)]
    rows = []
    for name, tp, fp in counts:
        assert tp + fp == reviews and tp <= frauds and fp <= total - frauds
        rows.append((name, tp, fp, tp / reviews, tp / frauds, frauds - tp))
    return rows


def chart():
    rows = compare()
    delta = rows[1][1] - rows[0][1]
    reduction = 1 - rows[1][2] / rows[0][2]
    assert delta == rows[0][2] - rows[1][2] == 145
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="362" viewBox="0 0 900 362" role="img">',
           '<title>Historical test comparison at 1,362 alerts per model</title>',
           '<rect width="900" height="362" rx="15" fill="#102d3a"/>',
           '<g font-family="system-ui, sans-serif" fill="white">',
           '<text x="32" y="36" font-size="16" fill="#84e0cd">HISTORICAL TEST  /  118,108 TRANSACTIONS  /  4,064 FRAUDS</text>',
           f'<text x="32" y="83" font-size="30" font-weight="bold">{delta} more fraud cases at the same review volume</text>']
    for i, (name, tp, fp, precision, recall, missed) in enumerate(rows):
        y = 128 + i * 85
        w = round(836 * precision)
        svg.extend([f'<text x="32" y="{y}" font-size="19">{name}</text>',
                    f'<text x="868" y="{y}" text-anchor="end" font-size="17">Precision {precision:.1%}   /   Recall {recall:.1%}</text>',
                    f'<rect x="32" y="{y+12}" width="836" height="37" fill="#ffc182"/>',
                    f'<rect x="32" y="{y+12}" width="{w}" height="37" fill="#84e0cd"/>',
                    f'<text x="47" y="{y+37}" font-size="18" fill="#102d3a">{tp:,} frauds caught</text>',
                    f'<text x="{32+w+(836-w)/2}" y="{y+36}" text-anchor="middle" font-size="14" fill="#102d3a">{fp} false alerts</text>'])
    svg += [f'<text x="32" y="306" font-size="18">False alerts fell by {reduction:.1%}. XGBoost still missed {rows[1][-1]:,} frauds.</text>',
            '<text x="32" y="335" font-size="15" fill="#bfd2da">Logistic cutoff 0.50 compared with the top 1,362 XGBoost scores. Saved run only.</text>',
            '</g></svg>']
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    print(chart(), end="")
