import { useEffect, useId, useMemo, useRef, useState } from 'react'

export const pct = (value, digits = 1) => value == null || !Number.isFinite(Number(value)) ? '—' : (100 * Number(value)).toFixed(digits) + '%'
export const fix = (value, digits = 0) => value == null || !Number.isFinite(Number(value)) ? '—' : Number(value).toFixed(digits)
export const count = (value) => value == null ? '—' : Number(value).toLocaleString('en-US')
export const titleCase = (value) => value.replace(/_/g, ' ').replace(/\b\w/g, (letter) => letter.toUpperCase())
export const snapshotURL = (name) => import.meta.env.BASE_URL + 'snapshot/' + name
const cache = new Map()

export function snapshot(name) {
  if (!cache.has(name)) {
    const request = fetch(snapshotURL(name), { cache: 'no-cache' }).then((response) => {
      if (!response.ok) throw new Error('Snapshot unavailable: ' + name)
      return response.json()
    })
    cache.set(name, request)
    request.catch(() => { if (cache.get(name) === request) cache.delete(name) })
  }
  return cache.get(name)
}

export function useSnapshot(name) {
  const [result, setResult] = useState({})
  useEffect(() => {
    if (!name) return
    let subscribed = true
    snapshot(name).then(
      (data) => { if (subscribed) setResult({ name, data }) },
      (error) => { if (subscribed) setResult({ name, error }) },
    )
    return () => { subscribed = false }
  }, [name])
  return result.name === name ? result : {}
}

export function Wait({ error }) {
  return error ? <Alert kind="error">This snapshot couldn’t be loaded. Refresh the page to try again.</Alert> : <p className="caption" role="status">Loading data…</p>
}

export function Alert({ children, kind = 'info' }) {
  return <div className={'alert ' + kind} role={kind === 'error' ? 'alert' : 'status'}>{children}</div>
}

export function Caption({ children }) { return <p className="caption">{children}</p> }

export function Columns({ children, sizes, className = '' }) {
  return <div className={'columns ' + className} style={{ '--columns': (sizes ?? Array.from({ length: children.length }, () => 1)).map((size) => 'minmax(0,' + size + 'fr)').join(' ') }}>{children}</div>
}

export function Metric({ label, value, delta, direction, inverse = false, help }) {
  const down = direction === 'down'
  return <div className="metric" title={help}>
    <div className="metric-label">{label}{help && <span className="help-mark" aria-hidden="true"> ⓘ</span>}</div>
    <div className="metric-value">{value}</div>
    {delta != null && <div className={'metric-delta ' + (down !== inverse ? 'negative' : 'positive')}>{down ? '↓ ' : '↑ '}{delta}</div>}
  </div>
}

export function Tabs({ labels, selected, onChange, nested = false }) {
  const id = useId()
  const refs = useRef([])
  const strip = useRef(null)
  const [edges, setEdges] = useState({ left: false, right: false })
  useEffect(() => {
    const element = strip.current
    function update() {
      setEdges({ left: element.scrollLeft > 1, right: element.scrollLeft + element.clientWidth < element.scrollWidth - 1 })
    }
    update()
    const observer = new ResizeObserver(update)
    observer.observe(element)
    element.addEventListener('scroll', update, { passive: true })
    document.fonts.ready.then(update)
    return () => { observer.disconnect(); element.removeEventListener('scroll', update) }
  }, [])
  function scroll(direction) {
    strip.current.scrollBy({ left: direction * Math.max(150, Math.min(400, strip.current.clientWidth / 2)), behavior: 'smooth' })
  }
  function navigate(event, index) {
    const next = {
      ArrowLeft: (index - 1 + labels.length) % labels.length,
      ArrowRight: (index + 1) % labels.length, Home: 0, End: labels.length - 1,
    }[event.key]
    if (next === undefined) return
    event.preventDefault()
    onChange(next)
    refs.current[next]?.focus()
  }
  return <div className={'tab-frame' + (nested ? ' nested-tabs' : '')}>
    <div ref={strip} role="tablist" aria-label={nested ? 'Section views' : 'Dashboard tabs'} className="tabs">
      {labels.map((label, index) => <button type="button" role="tab" id={id + '-' + index} ref={(element) => { refs.current[index] = element }}
        key={label} aria-selected={index === selected} tabIndex={index === selected ? 0 : -1} onClick={() => onChange(index)}
        onKeyDown={(event) => navigate(event, index)}>{label}</button>)}
    </div>
    {edges.left && <button type="button" className="tab-scroll previous" aria-label="Scroll tabs left" onClick={() => scroll(-1)} />}
    {edges.right && <button type="button" className="tab-scroll next" aria-label="Scroll tabs right" onClick={() => scroll(1)} />}
  </div>
}

export function Pills({ label, options, value, onChange }) {
  return <fieldset className="pills">
    <legend>{label}</legend>
    <div>{options.map((option) => <button key={option} type="button" aria-pressed={value === option} onClick={() => onChange(option)}>{option}</button>)}</div>
  </fieldset>
}

export function Select({ label, options, value, onChange, format = String }) {
  if (options.length > 35) return <SearchSelect label={label} options={options} value={value} onChange={onChange} format={format} />
  return <label className="field"><span>{label}</span><span className="select-wrap">
    <select value={value ?? ''} onChange={(event) => onChange(options.find((item) => String(item) === event.target.value))}>
      {!options.length && <option value="">No options</option>}
      {options.map((option) => <option value={option} key={option}>{format(option)}</option>)}
    </select>
  </span></label>
}

function SearchSelect({ label, options, value, onChange, format }) {
  const id = useId()
  const control = useRef(null)
  const input = useRef(null)
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const [active, setActive] = useState(0)
  const matches = options.filter((option) => format(option).toLowerCase().includes(query.toLowerCase()))
  useEffect(() => { if (open) input.current?.focus() }, [open])
  useEffect(() => { if (open) document.getElementById(id + '-' + active)?.scrollIntoView({ block: 'nearest' }) }, [open, active, id])
  function pick(option) {
    if (option === undefined) return
    onChange(option)
    setOpen(false)
    control.current?.focus()
  }
  return <div className="field searchable" onBlur={(event) => { if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false) }}>
    <span id={id + '-label'}>{label}</span>
    <button type="button" className="select-button" ref={control} aria-labelledby={id + '-label ' + id + '-selected'}
      aria-expanded={open} aria-haspopup="listbox" onClick={() => { setOpen(!open); setQuery(''); setActive(0) }}><span id={id + '-selected'}>{format(value ?? '')}</span></button>
    {open && <div className="select-popover">
      <input type="search" ref={input} value={query} aria-label={'Search ' + label} role="combobox"
        aria-autocomplete="list" aria-expanded="true" aria-controls={id + '-options'} aria-activedescendant={matches.length ? id + '-' + active : undefined} placeholder="Search..."
        onChange={(event) => { setQuery(event.target.value); setActive(0) }}
        onKeyDown={(event) => {
          if (event.key === 'Escape') { setOpen(false); control.current?.focus() }
          if (event.key === 'Enter') { event.preventDefault(); pick(matches[active]) }
          if (event.key === 'ArrowDown') { event.preventDefault(); setActive(Math.min(matches.length - 1, active + 1)) }
          if (event.key === 'ArrowUp') { event.preventDefault(); setActive(Math.max(0, active - 1)) }
        }}
      />
      <div className="select-options" role="listbox" id={id + '-options'} aria-labelledby={id + '-label'}>
        {matches.map((option, index) => <button id={id + '-' + index} className={index === active ? 'active' : ''} type="button"
          key={option} role="option" aria-selected={value === option} onClick={() => pick(option)}>{format(option)}</button>)}
        {!matches.length && <p className="caption">No results</p>}
      </div>
    </div>}
  </div>
}

export function MultiSelect({ label, options, value, onChange, format = String, limit = Infinity }) {
  const id = useId()
  const input = useRef(null)
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const add = (option) => {
    if (value.length < limit) onChange([...value, option])
    setQuery('')
  }
  const matches = options.filter((option) => !value.includes(option) && format(option).toLowerCase().includes(query.toLowerCase()))
  return <div className="field searchable" onBlur={(event) => { if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false) }}>
    <label htmlFor={id}>{label}</label>
    <div className="multi-control">
      {value.map((option) => <button type="button" className="chip" key={option} aria-label={'Remove ' + format(option)}
        onClick={() => onChange(value.filter((item) => item !== option))}>{format(option)} <span aria-hidden="true">×</span></button>)}
      <input id={id} ref={input} type="text" placeholder={value.length ? '' : 'Choose options'} autoComplete="off" value={query}
        aria-expanded={open} aria-controls={id + '-options'} onFocus={() => setOpen(true)} onClick={() => setOpen(true)}
        onChange={(event) => { setQuery(event.target.value); setOpen(true) }}
        onKeyDown={(event) => {
          if (event.key === 'Escape') setOpen(false)
          if (event.key === 'Enter' && matches.length) { event.preventDefault(); add(matches[0]) }
          if (event.key === 'Backspace' && !query && value.length) onChange(value.slice(0, -1))
        }} />
      {value.length > 0 && <button className="clear-selection" type="button" aria-label={'Clear ' + label} onClick={() => onChange([])}>×</button>}
      <button className="multi-toggle" type="button" aria-label={'Show ' + label + ' options'} aria-expanded={open}
        onClick={() => { if (open) setOpen(false); else input.current?.focus() }} />
    </div>
    {open && <div className="select-popover select-options" role="listbox" id={id + '-options'} aria-label={label}>
      {matches.map((option) => <button key={option} type="button" role="option" aria-selected="false" onClick={() => add(option)}>{format(option)}</button>)}
      {!matches.length && <p className="caption">{query ? 'No results' : 'All options selected'}</p>}
    </div>}
  </div>
}

export function Range({ label, min, max, step = 1, value, onChange, format = String, hideEnds = false }) {
  return <label className="field range"><span>{label}</span>
    <span className="range-track"><output style={{ left: 100 * (value - min) / (max - min) + '%' }}>{format(value)}</output>
      <input type="range" min={min} max={max} step={step} value={value} aria-valuetext={format(value)}
        style={{ '--range-progress': 100 * (value - min) / (max - min) + '%' }} onChange={(event) => onChange(Number(event.target.value))} /></span>
    {!hideEnds && <span className="range-ends"><span>{format(min)}</span><span>{format(max)}</span></span>}
  </label>
}

export function NumberControl({ label, min = 0, max, value, onChange }) {
  const update = (number) => onChange(Math.min(max, Math.max(min, number || 0)))
  return <label className="field"><span>{label}</span><span className="number-control">
    <input type="number" min={min} max={max} value={value} onChange={(event) => update(Number(event.target.value))} />
    <button type="button" aria-label={'Decrease ' + label} onClick={() => update(value - 1)}>−</button>
    <button type="button" aria-label={'Increase ' + label} onClick={() => update(value + 1)}>+</button>
  </span></label>
}

export function Expander({ label, children }) {
  return <details className="expander"><summary>{label}</summary><div className="expander-content">{children}</div></details>
}

const display = (value) => value == null ? '' : typeof value === 'boolean' ? (value ? '✓' : '–') : typeof value === 'number' ? Number(value.toPrecision(8)).toLocaleString('en-US', { useGrouping: false, maximumFractionDigits: 8 }) : String(value)
const toCSV = (value) => '"' + String(value ?? '').replaceAll('"', '""') + '"'

export function Table({ rows = [], columns, formats = {}, labels = {}, height = 400, index = false, progress = [], name = 'table' }) {
  const [sort, setSort] = useState({ column: null, descending: false })
  const [showSearch, setShowSearch] = useState(false)
  const [query, setQuery] = useState('')
  const [columnOrder, setColumnOrder] = useState([])
  const [hiddenColumns, setHiddenColumns] = useState([])
  const [widths, setWidths] = useState({})
  const wrapper = useRef(null)
  const draggedColumn = useRef(null)
  const resizeStart = useRef(null)
  const sourceColumns = columns ?? [...new Set(rows.flatMap(Object.keys))]
  const orderedColumns = [...columnOrder.filter((key) => sourceColumns.includes(key)), ...sourceColumns.filter((key) => !columnOrder.includes(key))]
  const headers = orderedColumns.filter((key) => !hiddenColumns.includes(key))
  const shown = useMemo(() => {
    const search = query.toLowerCase()
    const view = search ? rows.filter((row) => Object.values(row).some((value) => display(value).toLowerCase().includes(search))) : [...rows]
    if (!sort.column) return view
    const key = sort.column
    return view.sort((a, b) => {
      if (a[key] == null) return b[key] == null ? 0 : 1
      if (b[key] == null) return -1
      const value = typeof a[key] === 'number' && typeof b[key] === 'number' ? a[key] - b[key] : String(a[key]).localeCompare(String(b[key]))
      return sort.descending ? -value : value
    })
  }, [query, rows, sort])
  function download() {
    const csv = [headers.map((key) => toCSV(labels[key] ?? key)).join(','), ...shown.map((row) => headers.map((key) => toCSV(row[key])).join(','))].join('\r\n')
    const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }))
    const link = Object.assign(document.createElement('a'), { href: url, download: name + '.csv' })
    link.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
  function moveColumn(destination) {
    const source = draggedColumn.current
    draggedColumn.current = null
    if (!source || source === destination) return
    const next = orderedColumns.filter((key) => key !== source)
    next.splice(orderedColumns.indexOf(destination), 0, source)
    setColumnOrder(next)
  }
  function resizeColumn(key, width) {
    setWidths((current) => ({ ...current, [key]: Math.max(64, Math.min(900, width)) }))
  }
  return <div className="table-wrap" ref={wrapper}>
    <div className="table-tools">
      {showSearch && <input type="search" autoFocus aria-label="Search table" placeholder="Search table" value={query} onChange={(event) => setQuery(event.target.value)} />}
      <button type="button" title="Search table" aria-label="Search table" onClick={() => { setShowSearch(!showSearch); if (showSearch) setQuery('') }}>⌕</button>
      <button type="button" title="Download CSV" aria-label="Download CSV" onClick={download}>↓</button>
      {orderedColumns.length > 1 && <details className="table-columns"><summary aria-label="Show or hide columns" title="Show or hide columns">▥</summary>
        <div className="table-column-list">{orderedColumns.map((key) => <label key={key}>
          <input type="checkbox" checked={!hiddenColumns.includes(key)}
            disabled={headers.length <= 1 && !hiddenColumns.includes(key)}
            onChange={(event) => setHiddenColumns(event.target.checked ? hiddenColumns.filter((value) => value !== key) : [...hiddenColumns, key])} />
          {labels[key] ?? key}
        </label>)}</div></details>}
      <button type="button" title="Toggle fullscreen" aria-label="Toggle fullscreen" onClick={() => {
        const action = document.fullscreenElement ? document.exitFullscreen?.() : wrapper.current?.requestFullscreen?.()
        action?.catch(() => {})
      }}>⛶</button>
    </div>
    <div className="table-scroll" style={{ maxHeight: height }} tabIndex={0}>
      <table aria-label={name}><thead><tr>{index && <th scope="col"><span className="sr-only">Row</span></th>}
        {headers.map((key) => <th key={key} scope="col" style={widths[key] ? { width: widths[key], minWidth: widths[key] } : undefined}
          aria-sort={sort.column === key ? sort.descending ? 'descending' : 'ascending' : 'none'}
          onDragOver={(event) => { if (draggedColumn.current) event.preventDefault() }} onDrop={() => moveColumn(key)}>
          <button type="button" draggable onDragStart={(event) => {
            draggedColumn.current = key
            event.dataTransfer.setData('text/plain', labels[key] ?? key)
            event.dataTransfer.effectAllowed = 'move'
          }} onDragEnd={() => { draggedColumn.current = null }}
            onClick={() => setSort({ column: key, descending: sort.column === key && !sort.descending })}>{labels[key] ?? key}
            {sort.column === key ? sort.descending ? ' ↓' : ' ↑' : ''}</button>
          <button type="button" className="column-resize" aria-label={'Resize ' + (labels[key] ?? key)}
            onPointerDown={(event) => {
              event.currentTarget.setPointerCapture(event.pointerId)
              resizeStart.current = { x: event.clientX, width: event.currentTarget.parentElement.offsetWidth }
            }} onPointerMove={(event) => {
              if (event.currentTarget.hasPointerCapture(event.pointerId) && resizeStart.current) {
                resizeColumn(key, resizeStart.current.width + event.clientX - resizeStart.current.x)
              }
            }} onLostPointerCapture={() => { resizeStart.current = null }} onDoubleClick={() => setWidths((current) => ({ ...current, [key]: undefined }))}
            onKeyDown={(event) => {
              const delta = { ArrowLeft: -16, ArrowRight: 16 }[event.key]
              if (delta) { event.preventDefault(); resizeColumn(key, event.currentTarget.parentElement.offsetWidth + delta) }
            }} />
        </th>)}</tr></thead>
        <tbody>{shown.map((row, rowIndex) => <tr key={rowIndex}>{index && <td className="row-index">{row.rank ?? rowIndex + 1}</td>}
          {headers.map((key) => <td key={key} style={widths[key] ? { maxWidth: widths[key] } : undefined} className={typeof row[key] === 'number' ? 'numeric' : ''}>
            {progress.includes(key) && row[key] != null && <progress max="1" value={row[key]} aria-label={labels[key] ?? key}/>}
            {formats[key] ? formats[key](row[key]) : display(row[key])}</td>)}</tr>)}
          {!shown.length && <tr><td colSpan={Math.max(1, headers.length + Number(index))} className="empty-table">No rows to display</td></tr>}</tbody>
      </table>
    </div>
  </div>
}

let plotly
const getPlot = () => (plotly ??= import('plotly.js-basic-dist-min').then((module) => module.default))
export function Chart({ traces, layout, label }) {
  const target = useRef(null)
  const [error, setError] = useState(false)
  useEffect(() => {
    const element = target.current
    let mounted = true
    let library
    const observer = new ResizeObserver(() => {
      if (element.offsetWidth && element._fullLayout) library?.Plots.resize(element).catch(() => {})
    })
    getPlot().then((plot) => {
      if (mounted) { library = plot; observer.observe(element) }
    }).catch(() => {})
    return () => { mounted = false; observer.disconnect(); library?.purge(element) }
  }, [])
  useEffect(() => {
    const element = target.current
    let mounted = true
    getPlot().then((plot) => {
      if (!mounted) return
      return plot.react(element, traces, {
        font: { family: 'Source Sans, sans-serif', color: '#262730', size: 13 },
        colorway: ['#0068c9', '#83c9ff', '#ff2b2b', '#ffabab', '#29b09d', '#7defa1', '#ff8700', '#ffd16a', '#6d3fc0', '#d5dae5'],
        margin: { l: 44, r: 16, t: 28, b: 38 },
        paper_bgcolor: 'transparent', plot_bgcolor: 'transparent',
        height: 320, autosize: true, uirevision: label, ...layout,
      }, { responsive: true, displaylogo: false, scrollZoom: false })
    }).catch(() => { if (mounted) setError(true) })
    return () => { mounted = false }
  }, [traces, layout, label])
  return error ? <Alert kind="error">The chart couldn’t be displayed.</Alert> : <div ref={target} className="chart" role="img" aria-label={label} />
}

export const SurfaceColors = { Hard: '#1f77b4', Clay: '#e07a3a', Grass: '#2ca02c', Carpet: '#9467bd' }
export const SurfaceBadges = { Hard: '🔵 Hard', Clay: '🟠 Clay', Grass: '🟢 Grass', Carpet: '🟣 Indoor', 'Indoor Hard': '🟣 Indoor' }

export function Footer() {
  return <footer><p>Powered by <a href="https://www.betting-oracle.com" target="_blank" rel="noreferrer">Betting Oracle</a></p>
    <p>Sports Prediction Analytics</p>
    <a href="https://www.betting-oracle.com" target="_blank" rel="noreferrer"><img height="60" src={import.meta.env.BASE_URL + 'betting-oracle.png'} alt="Betting Oracle Logo" /></a>
  </footer>
}

