// All SVG units are feet. The video uses normalized image coordinates.
const blue = '#145fcb', red = '#bc302e'
const end = `
  <path fill="#be793c" fill-opacity=".17" d="M0 17h19v16H0z"/>
  <path d="M0 3H14.2A23.75 23.75 0 0 1 14.2 47H0 M0 17H19V33H0"/>
  <path d="M19 19a6 6 0 0 1 0 12"/>
  <path d="M19 31a6 6 0 0 1 0-12" stroke-dasharray="1 .85"/>
  <path d="M4 21h1.25a4 4 0 0 1 0 8H4M28 0v3M28 50v-3M7 17v-.8m3 .8v-.8m3 .8v-.8m3 .8v-.8M7 33v.8m3-.8v.8m3-.8v.8m3-.8v.8"/>
  <path stroke="#493427" stroke-width=".45" d="M4 22v6M4 25h.5"/>
  <circle cx="5.25" cy="25" r=".75" stroke="#a94720" stroke-width=".4"/>`

export function drawFloor(svg, id) {
  const strips = Array.from({length:36}, (_,i) => {
    const y = i * 1.6 - 3
    const opacity = [.04,.08,.15,.025,.07,.12,.03][i%7]
    return `<rect x="-3" y="${y}" width="100" height="1.6" fill="#fffcee" opacity="${opacity}"/>
    <path d="M-3 ${y}h100 M${i*13%24} ${y}v1.6m26 0v-1.6m26 0v1.6m26 0v-1.6" stroke="#8d6338" stroke-opacity=".12" stroke-width=".055"/>`
  }).join('')
  svg.innerHTML = `<defs><linearGradient id="${id}" x2="0" y2="1">
    <stop stop-color="#eed0a7"/><stop offset=".5" stop-color="#f6dbb1"/><stop offset="1" stop-color="#e9c699"/></linearGradient></defs>
    <rect x="-4" y="-4" width="102" height="58" fill="url(#${id})"/>${strips}
    <g stroke="#805b39" stroke-width=".26" stroke-linejoin="round" fill="none">
      <rect width="94" height="50"/><path d="M47 0v50"/>
      <circle cx="47" cy="25" r="6"/><circle cx="47" cy="25" r="2"/>
      ${end}<g transform="translate(94 0) scale(-1 1)">${end}</g>
    </g>`
}

export function frameAt(frames, time) {
  let lo = 0, hi = frames.length
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1
    if (frames[mid].t <= time) lo = mid
    else hi = mid
  }
  return lo
}

export const directions = ['→ Right','↘ Down-right','↓ Down','↙ Down-left','← Left','↖ Up-left','↑ Up','↗ Up-right']

function defenderAngle(players, setter, runner) {
  if (!setter || setter.estimated) return null
  const gap = (a,b) => Math.hypot(a.xy[0]-b.xy[0], a.xy[1]-b.xy[1])
  let best = Infinity, angle = null
  for (const p of players) {
    if (p.team === setter.team || p === runner || p.estimated) continue
    const distance = gap(p,setter)
    // Use the classifier's proximity limit and favor defenders near both players.
    if (distance < .5 || distance > 6.5) continue
    const score = distance + (runner && !runner.estimated ? gap(p,runner) : 0)
    if (score < best) {
      best = score
      angle = Math.atan2(p.xy[1]-setter.xy[1], p.xy[0]-setter.xy[0]) * 180 / Math.PI
    }
  }
  return angle
}

export function screenFacing(frames, event) {
  // Anchor the angle and ID to the encounter so they don't jump during playback.
  const start = frames[frameAt(frames, event.start)]
  const players = start.players.filter(p => p.xy)
  const [setter, runner] = event.actors.map(id => players.find(p => p.id === id))
  const angle = event.screenAngle ?? defenderAngle(players, setter, runner)
  if (!Number.isFinite(angle)) return {shot:start.shot, label:'Direction unknown', offset:[0,0]}
  const label = directions[(Math.round(angle / 45)+8)%8]
  // Prefer the stem end, then either flank if another player occupies that spot.
  let offset, clearance = -1
  for (const shift of [0,65,-65]) {
    const r = (angle+shift) * Math.PI / 180
    const dx = -3.1*Math.cos(r), dy = -3.1*Math.sin(r)
    const gap = setter ? Math.min(...players.filter(p => p !== setter).map(p =>
      Math.hypot(setter.xy[0]+dx-p.xy[0], setter.xy[1]+dy-p.xy[1]))) : Infinity
    if (gap > clearance) {
      clearance = gap
      offset = [dx,dy]
    }
    if (clearance >= 3.4) break
  }
  return {angle, label, offset, shot:start.shot}
}

const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)')

export const shotResultTime = event => event.contact ?? event.end

// Use the film clock so a paused frame, seek and SVG export agree.
export function shotPulse(frames, index, event, time) {
  const age = time - event.start
  const sinceResult = time - shotResultTime(event)
  if (age < 0 || sinceResult >= .72 || !event.actors[0] ||
      frames[frameAt(frames,event.start)].shot !== frames[index].shot) return ''
  const color = sinceResult < 0 ? 'white' : event.outcome === 'made' ? '#008747' :
    event.outcome === 'missed' ? '#dc2626' : 'white'
  const finish = Math.max(0,sinceResult / .72)
  const radius = reducedMotion.matches ? 3 : 1.05 + 2.6 * (1 - Math.exp(-3.3 * age)) + 1.1 * finish
  return `<g class="shot-pulse" pointer-events="none" fill="none" stroke="${color}" opacity="${1-finish**2}">
    <circle r="${radius}" stroke-width=".85" opacity=".24"/>
    <circle r="${radius}" stroke-width=".4"/>
  </g>`
}

function screenSymbol({angle,offset}, id, color, pulse) {
  const known = Number.isFinite(angle)
  const path = 'M.65 -2.05V2.05M.65 0H-2'
  return `${known ? `<g class="screen-mark" transform="rotate(${angle})" stroke-linecap="round">
      <path d="${path}" stroke="white" stroke-width="1.38"/>
      <path d="${path}" stroke="#6f3385" stroke-width=".85"/>
    </g>` : ''}
    <g transform="translate(${offset.join(' ')})">
      <circle r="1.45" stroke="white" stroke-width=".24" fill="${known ? color : '#6f3385'}"/>
      ${pulse}
      <text y=".6" font-family="Arial,sans-serif" font-size="1.8" font-weight="700" text-anchor="middle" fill="white">${id}</text>
    </g>`
}

function playerSymbol(id, attacking, color, pulse) {
  return `${attacking ? `<circle r="1.72" stroke="white" stroke-width=".22" fill="${color}"/>` :
      `<path stroke-linecap="round" stroke="white" stroke-width="1.65" d="M-1.16-1.16l2.32 2.32m0-2.32l-2.32 2.32"/>
       <path stroke-linecap="round" stroke="${color}" stroke-width="1.2" d="M-1.16-1.16l2.32 2.32m0-2.32l-2.32 2.32"/>`}
    ${pulse}
    <text x="${attacking ? 0 : 1.95}" y="${attacking ? .65 : -1.45}" font-family="Arial,sans-serif"
      font-weight="700" font-size="1.95" text-anchor="middle" fill="${attacking?'white':'#761d20'}"
      stroke="#fff2da" stroke-width="${attacking?0:.48}" paint-order="stroke">${id}</text>`
}

function marker(p, xy, offense, handler, inferred, selected, screen, pulse) {
  const attacking = p.team === offense
  const ring = handler === p.id
  const color = attacking ? blue : red
  return `<g data-id="${p.id}" transform="translate(${xy.join(' ')})" opacity="${p.estimated ? .45 : 1}">
    <title>Track ${p.id}${ring ? ' · handler' : ''}${screen ? ' · Screen · '+screen.label : ''}</title>
    ${selected === p.id ? '<circle r="2.7" stroke="#152637" stroke-width=".3" fill="none" stroke-dasharray=".55 .45"/>' : ''}
    ${ring ? `<circle r="2.2" stroke="#ee7900" stroke-width=".5" fill="none" stroke-dasharray="${inferred ? '.8 .35':'none'}"/>` : ''}
    ${screen ? screenSymbol(screen,p.id,color,pulse) : playerSymbol(p.id,attacking,color,pulse)}</g>`
}

// Missing markers are display-only. Rebuild from film time even when stepping backward.
function missingMarkers(frames, index, offense, mode, blend, mix, pulses) {
  const frame = frames[index]
  const mapped = frame.players.filter(p => p.xy)
  if (mode === 'off' || mapped.length >= 10 || offense == null) return {svg:'',summary:''}
  const counts = [0,0], seen = new Set(), candidates = new Map()
  for (const p of mapped) {
    counts[p.team]++
    seen.add(p.id)
  }
  for (let i=index-1; i>=0; i--) {
    const past = frames[i], age = frame.t - past.t
    if (age > 3.25 || past.shot !== frame.shot) break
    for (const p of past.players) {
      if (seen.has(p.id) || !p.xy || p.estimated) continue
      if (!candidates.has(p.id)) candidates.set(p.id,{p,age,observations:0})
      candidates.get(p.id).observations++
    }
  }
  const result = []
  let predicted = 0
  for (const {p,age,observations} of candidates.values()) {
    if (age > 3 || observations < 3 || counts[p.team] >= 5 || mapped.length+result.length >= 10) continue
    const prediction = mode === 'predict' && frame.projections?.find(q => q.id === p.id && q.team === p.team)
    const next = frames[index+1]
    const target = prediction && blend && (next.players.find(q => q.id === p.id && q.xy) ||
      next.projections?.find(q => q.id === p.id))
    const [x,y] = prediction ? mix(prediction.xy,target?.xy) : p.xy
    if (mapped.some(q => q.team === p.team && Math.hypot(q.xy[0]-x,q.xy[1]-y) < 3)) continue
    // Keep the estimate anchored at the true diagram position even when an
    // observed player's marker would cover its number.
    const open = (a,b) => a >= 0 && a <= 94 && b >= 0 && b <= 50 &&
      mapped.every(q => Math.hypot(q.xy[0]-a,q.xy[1]-b) >= 3.8)
    const [dx,dy] = [[0,0],[4,0],[-4,0],[0,-4],[0,4]].find(([u,v]) => open(x+u,y+v)) || [0,0]
    const ageY = open(x+dx,y+dy+3) ? 3.6 : -2.6
    counts[p.team]++
    const color = p.team === offense ? blue : red
    const label = prediction ? (prediction.kind === 'bridge' ? 'Estimated between observations' : 'Forecast') : 'Last seen'
    if (prediction) predicted++
    result.push(`<g class="${prediction?'prediction':'last-seen'}" transform="translate(${x} ${y})" opacity=".78">
      <title>Track ${p.id} · ${label} · ${age.toFixed(1)} s since observation</title>
      ${dx || dy ? `<path d="M0 0L${dx} ${dy}" stroke="${color}" stroke-width=".25"/>` : ''}
      <g transform="translate(${dx} ${dy})">
      <circle r="1.85" fill="#fff8ed" stroke="${color}" stroke-width=".32" stroke-dasharray=".85 .6"/>
      ${pulses.get(p.id) ?? ''}
      <text y=".65" fill="${color}" font-family="Arial,sans-serif" font-size="1.95" font-weight="700" text-anchor="middle">${p.id}</text>
      <text y="${ageY}" fill="#172436" stroke="#fff8ed" stroke-width=".52" paint-order="stroke" font-family="Arial,sans-serif"
        font-size="1.6" font-weight="700" text-anchor="middle">${prediction?'≈ ':''}${age.toFixed(1)}s</text></g></g>`)
  }
  const stale = result.length-predicted
  return {svg:result.join(''),summary:(predicted ? ` · ${predicted} predicted` : '') + (stale ? ` · ${stale} last seen` : '')}
}

export function initCourt(board, overlay) {
  drawFloor(board, 'wood')
  board.insertAdjacentHTML('beforeend','<g id="paths" pointer-events="none"></g><g id="markers"></g>')
  const paths = board.querySelector('#paths'), markers = board.querySelector('#markers')
  let last, lastPaths
  return ({frames, offense}, time, index, selected, lines, labels, screens, mode, pulses) => {
    const f = frames[index], next = frames[index+1]
    const blend = next && next.shot === f.shot ? (time-f.t)/(next.t-f.t) : 0
    const elements = [], setters = [], tags = []
    const mix = (a,b) => b && blend ? a.map((v,i) => v+(b[i]-v)*blend) : a
    const team = offense ?? f.offense
    for (const p of f.players) {
      const q = blend ? next.players.find(player => player.id === p.id) : null
      if (p.xy) {
        const xy = mix(p.xy, q?.xy)
        const screen = screens.get(p.id)
        const symbol = marker(p,xy,team,f.handler,f.inferred,selected,screen,pulses.get(p.id) ?? '')
        if (screen) setters.push(symbol)
        else elements.push(symbol)
      }
      if (p.box && labels) {
        const [x,y,r] = mix(p.box,q?.box)
        tags.push(`<button tabindex="-1" aria-label="Track ${p.id}" data-id="${p.id}" class="pip ${p.team===team?'':'def'} ${selected===p.id?'active':''} ${f.handler===p.id?'has':''}" style="left:${(x+r)*50}%;top:${Math.max(8,y*100-1)}%">${p.id}</button>`)
      }
    }
    elements.push(...setters)
    if (lastPaths !== lines) {
      paths.innerHTML = lines
      lastPaths = lines
    }
    overlay.innerHTML = tags.join('')
    const missing = missingMarkers(frames,index,team,mode,blend,mix,pulses)
    if (last !== f) {
      document.querySelector('#missing').hidden = !!f.matrix
      last = f
    }
    const counts = document.querySelector('#players-count')
    const summary = `${elements.length} mapped · ${f.players.filter(p=>!p.estimated).length} detected` + missing.summary
    if (counts.textContent !== summary) counts.textContent = summary
    markers.innerHTML = missing.svg + elements.join('')
  }
}
