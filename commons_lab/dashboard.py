"""Streamlit dashboard: streamlit run commons_lab/dashboard.py [-- RESULTS_DIR]"""

import pathlib
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from commons_lab import metrics  # noqa: E402

LABELS = {'A': 'A: no talk, no shock', 'B': 'B: no talk, shock',
          'C': 'C: meeting, private catches', 'D': 'D: meeting, named catches'}
COLORS = dict(zip('ABCD', ('#257de0', '#f47230', '#00b894', '#f2a600')))
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
MEASURES = {
    'Average lake level (share of full)': 'mean_stock_share',
    'Fish left at the end': 'final_stock',
    'Unmet need, all rounds (fish)': 'shortfall',
    'Unmet need after the shock (fish)': 'shortfall_post',
    'Total catch (fish)': 'total_harvest',
    'Inequality of catches (Gini)': 'gini',
}


def show(fig, key, ytitle, xtitle=None, height=340):
  fig.update_layout(
      height=height, margin=dict(l=64, r=40, t=30, b=10), font_color=INK,
      plot_bgcolor='#ffffff', paper_bgcolor='#ffffff', hovermode='x unified',
      legend=dict(orientation='h', y=-0.25, x=0))
  fig.update_xaxes(title=xtitle, gridcolor=GRID, showgrid=False, linecolor=GRID)
  fig.update_yaxes(title=ytitle, gridcolor=GRID, zeroline=False, rangemode='tozero')
  st.plotly_chart(fig, key=key, theme=None, config={
      'displaylogo': False,
      'toImageButtonOptions': {'format': 'png', 'scale': 2, 'filename': key}})


def lines(series, shock, key, ytitle):
  """series: {condition: (x, y)}; condition letters label the line ends."""
  fig = go.Figure()
  for c, (x, y) in series.items():
    fig.add_scatter(x=x, y=y, name=LABELS[c], mode='lines',
                    line=dict(color=COLORS[c], width=2))
  # Lines that end close together share one label, e.g. "A, B".
  top = max(max(y) for _, y in series.values()) or 1
  ends = []
  for c, (x, y) in sorted(series.items(), key=lambda kv: kv[1][1][-1]):
    if ends and y[-1] - ends[-1][1] < 0.07 * top:
      ends[-1][2].append(c)
    else:
      ends.append((x[-1], y[-1], [c]))
  for x, y, names in ends:
    fig.add_annotation(x=x, y=y, text=', '.join(sorted(names)), showarrow=False,
                       xanchor='left', xshift=6, font_color=INK)
  if shock is not None:
    fig.add_vline(x=shock - 0.5, line=dict(color=MUTED, width=1, dash='dot'),
                  annotation_text='shock (B, C, D)', annotation_position='top',
                  annotation_font_color=MUTED)
  show(fig, key, ytitle, 'Round')


def main():
  st.set_page_config('Concordia Commons Lab', layout='wide')
  st.title('Concordia Commons Lab')
  results = sys.argv[1] if len(sys.argv) > 1 else 'results'
  runs, failed = metrics.load_all(results)
  if not runs:
    st.info(f'No completed runs in `{results}`.')
    return

  # Only runs with the same model, settings and code are comparable.
  groups = {}
  for r in runs:
    man = r['manifest']
    who = man['config']['model']['name'] if man['policy'] == 'llm' else (
        f'scripted "{man["policy"]}" policy, not AI')
    setup = man['run_id'].rsplit('-', 1)[-1]
    groups.setdefault(
        f'{who}, {man["config"]["rounds"]} rounds ({setup})', []).append(r)
  left, middle, right = st.columns([2, 2, 1])
  order = sorted(groups, key=lambda g: ('scripted' in g, -len(groups[g])))
  group = groups[left.selectbox('Experiment', order)]
  present = sorted({r['manifest']['condition'] for r in group})
  chosen = middle.multiselect('Conditions', present, present,
                              format_func=LABELS.get)
  seed = right.selectbox('Seed', sorted({r['manifest']['seed'] for r in group}))
  picked = {r['manifest']['condition']: r for r in group
            if r['manifest']['seed'] == seed
            and r['manifest']['condition'] in chosen}
  picked = dict(sorted(picked.items()))
  if not picked:
    st.info('No runs match these filters.')
    return
  cfg = group[0]['manifest']['config']
  shock = cfg['shock_round'] if cfg['shock_round'] <= cfg['rounds'] else None

  st.subheader(f'Fish in the lake, seed {seed}')
  stock = {}
  for c, r in picked.items():
    s = metrics.stock_path(r['rounds'])
    stock[c] = ([0, *s['round']], [cfg['capacity'], *s.stock_after_regrowth])
  lines(stock, shock, 'stock', 'Fish after regrowth')

  a, b = st.columns(2)
  with a:
    st.subheader('Unmet need per round')
    need = {}
    for c, r in picked.items():
      u = r['rounds'].groupby('round').unmet.sum()
      need[c] = (list(u.index), list(u))
    lines(need, shock, 'unmet', 'Fish short, whole village')
  with b:
    st.subheader('Total catch by household')
    fig = go.Figure()
    for c, r in picked.items():
      t = r['rounds'].groupby('agent').harvest.sum()
      fig.add_scatter(x=[c] * len(t), y=t, text=t.index, mode='markers',
                      name=LABELS[c], marker=dict(
                          color=COLORS[c], size=10, opacity=0.75,
                          line=dict(color='#ffffff', width=2)),
                      hovertemplate='%{text}: %{y}<extra></extra>')
    fig.add_hline(y=cfg['target'] * cfg['rounds'],
                  line=dict(color=MUTED, width=1, dash='dot'),
                  annotation_text='need', annotation_font_color=MUTED)
    fig.update_layout(hovermode='closest')
    show(fig, 'payoff', 'Fish caught in all rounds', 'Condition')

  st.subheader('Across seeds')
  table = pd.DataFrame([metrics.summarize(r) for r in group])
  table = table[table.condition.isin(chosen)]
  name = st.selectbox('Measure', MEASURES)
  fig = go.Figure()
  for c in chosen:
    d = table[table.condition == c]
    y = d[MEASURES[name]]
    fig.add_scatter(x=[c] * len(y), y=y, text=d.seed, mode='markers',
                    name=LABELS[c], marker=dict(
                        color=COLORS[c], size=10, opacity=0.75,
                        line=dict(color='#ffffff', width=2)),
                    hovertemplate='seed %{text}: %{y:.3g}<extra></extra>')
    fig.add_scatter(x=[c], y=[y.mean()], mode='markers', showlegend=False,
                    marker=dict(symbol='line-ew', size=34,
                                line=dict(color=INK, width=2)),
                    error_y=dict(type='data', symmetric=False, color=INK,
                                 thickness=1, width=0, array=[y.max() - y.mean()],
                                 arrayminus=[y.mean() - y.min()]),
                    hovertemplate='mean %{y:.3g}<extra></extra>')
  fig.update_layout(hovermode='closest')
  show(fig, 'across_seeds', name, 'Condition')
  counts = ', '.join(f'{c}: {n}' for c, n in
                     table.condition.value_counts().sort_index().items())
  st.caption(f'Each dot is one run. The bar is the mean and the thin line runs '
             f'from lowest to highest; it is not a confidence interval. Runs: '
             f'{counts}.')

  st.subheader('Transcript')
  l, m = st.columns(2)
  c = l.selectbox('Condition', list(picked), format_func=LABELS.get)
  rnd = m.slider('Round', 1, cfg['rounds'], 1) if cfg['rounds'] > 1 else 1
  run = picked[c]
  said = [e for e in run['events'] if e['type'] == 'message' and e['round'] == rnd]
  if c not in 'CD':
    st.caption('This condition has no village meeting.')
  elif not said:
    st.caption('No meeting was held: the lake was already empty.')
  for e in said:
    st.markdown(f'**{e["agent"]}**: ' + (
        '_stayed silent_' if e['abstained'] else escape(e['text'])))
  now = run['rounds'][run['rounds']['round'] == rnd]
  st.dataframe(now[['agent', 'stock_before', 'request', 'harvest', 'unmet',
                    'cumulative', 'invalid']], hide_index=True)

  with st.expander('All run metrics'):
    st.dataframe(table, hide_index=True)
    st.download_button('Download CSV', table.to_csv(index=False), 'summary.csv')
  bad = int(table.invalid.sum())
  st.caption(f'Invalid decisions in this experiment: {bad}. Incomplete or failed '
             f'runs in the results folder: {len(failed)}. Simulated agents are '
             'not evidence about how real people behave.')



def escape(text):
  """Model output is untrusted; show Markdown characters literally."""
  return ''.join('\\' + ch if ch in r'\`*_{}[]()#+-.!|<>$~:' else ch for ch in text)


main()
