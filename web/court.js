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

function screenSymbol({angle,offset}, id, color) {
  const known = Number.isFinite(angle)
  const path = 'M.65 -2.05V2.05M.65 0H-2'
  return `${known ? `<g class="screen-mark" transform="rotate(${angle})" stroke-linecap="round">
      <path d="${path}" stroke="white" stroke-width="1.38"/>
      <path d="${path}" stroke="#6f3385" stroke-width=".85"/>
    </g>` : ''}
    <g transform="translate(${offset.join(' ')})">
      <circle r="1.45" stroke="white" stroke-width=".24" fill="${known ? color : '#6f3385'}"/>
      <text y=".6" font-family="Arial,sans-serif" font-size="1.8" font-weight="700" text-anchor="middle" fill="white">${id}</text>
    </g>`
}

function playerSymbol(id, attacking, color) {
  return `${attacking ? `<circle r="1.72" stroke="white" stroke-width=".22" fill="${color}"/>` :
      `<path stroke-linecap="round" stroke="white" stroke-width="1.65" d="M-1.16-1.16l2.32 2.32m0-2.32l-2.32 2.32"/>
       <path stroke-linecap="round" stroke="${color}" stroke-width="1.2" d="M-1.16-1.16l2.32 2.32m0-2.32l-2.32 2.32"/>`}
    <text x="${attacking ? 0 : 1.95}" y="${attacking ? .65 : -1.45}" font-family="Arial,sans-serif"
      font-weight="700" font-size="1.95" text-anchor="middle" fill="${attacking?'white':'#761d20'}"
      stroke="#fff2da" stroke-width="${attacking?0:.48}" paint-order="stroke">${id}</text>`
}

function marker(p, xy, offense, handler, inferred, selected, screen) {
  const attacking = p.team === offense
  const ring = handler === p.id
  const color = attacking ? blue : red
  return `<g data-id="${p.id}" transform="translate(${xy.join(' ')})" opacity="${p.estimated ? .45 : 1}">
    <title>Track ${p.id}${ring ? ' · handler' : ''}${screen ? ' · Screen · '+screen.label : ''}</title>
    ${selected === p.id ? '<circle r="2.7" stroke="#152637" stroke-width=".3" fill="none" stroke-dasharray=".55 .45"/>' : ''}
    ${ring ? `<circle r="2.2" stroke="#ee7900" stroke-width=".5" fill="none" stroke-dasharray="${inferred ? '.8 .35':'none'}"/>` : ''}
    ${screen ? screenSymbol(screen,p.id,color) : playerSymbol(p.id,attacking,color)}</g>`
}

// Rebuild from the film time, so seeking backward never reveals a future position.
function lastSeen(frames, index, offense) {
  const frame = frames[index]
  const mapped = frame.players.filter(p => p.xy)
  if (mapped.length >= 10 || offense == null) return []
  const counts = [0,0], seen = new Set(), candidates = new Map()
  for (const p of mapped) {
    counts[p.team]++
    seen.add(p.id)
  }
  for (let i=index-1; i>=0; i--) {
    const past = frames[i], age = frame.t - past.t
    if (age > 3 || past.shot !== frame.shot) break
    for (const p of past.players) {
      if (seen.has(p.id) || !p.xy || p.estimated) continue
      if (!candidates.has(p.id)) candidates.set(p.id,{p,age,observations:0})
      candidates.get(p.id).observations++
    }
  }
  const result = []
  for (const {p,age,observations} of candidates.values()) {
    if (observations < 3 || counts[p.team] >= 5 || mapped.length+result.length >= 10) continue
    const [x,y] = p.xy
    if (mapped.some(q => q.team === p.team && Math.hypot(q.xy[0]-x,q.xy[1]-y) < 3)) continue
    const ageY = y > 47 || mapped.some(q => Math.hypot(q.xy[0]-x,q.xy[1]-y-3) < 3) ? -2.6 : 3.6
    counts[p.team]++
    const color = p.team === offense ? blue : red
    result.push(`<g class="last-seen" transform="translate(${x} ${y})" opacity=".7">
      <title>Track ${p.id} · Last seen ${age.toFixed(1)} s ago</title>
      <circle r="1.85" fill="#fff8ed" stroke="${color}" stroke-width=".32" stroke-dasharray=".85 .6"/>
      <text y=".65" fill="${color}" font-family="Arial,sans-serif" font-size="1.95" font-weight="700" text-anchor="middle">${p.id}</text>
      <text y="${ageY}" fill="#172436" stroke="#fff8ed" stroke-width=".52" paint-order="stroke" font-family="Arial,sans-serif"
        font-size="1.6" font-weight="700" text-anchor="middle">${age.toFixed(1)}s</text></g>`)
  }
  return result
}

export function initCourt(board, overlay) {
  drawFloor(board, 'wood')
  board.insertAdjacentHTML('beforeend','<g id="paths"></g><g id="markers"></g>')
  const paths = board.querySelector('#paths'), markers = board.querySelector('#markers')
  let last, oldTeam, oldShow, missing = []
  return ({frames, offense}, time, index, selected, trails, labels, screens, showLast) => {
    const f = frames[index], next = frames[index+1]
    const blend = next && next.shot === f.shot ? (time-f.t)/(next.t-f.t) : 0
    const elements = [], setters = [], lines = [], tags = []
    const mix = (a,b) => b && blend ? a.map((v,i) => v+(b[i]-v)*blend) : a
    const team = offense ?? f.offense
    for (const p of f.players) {
      const q = blend ? next.players.find(player => player.id === p.id) : null
      if (p.xy) {
        const xy = mix(p.xy, q?.xy)
        const screen = screens.get(p.id)
        const symbol = marker(p,xy,team,f.handler,f.inferred,selected,screen)
        if (screen) setters.push(symbol)
        else elements.push(symbol)
        if (trails) {
          const points = [xy]
          for (let j = index - 1; j >= 0 && f.t - frames[j].t <= .875; j--) {
            if (frames[j].shot !== f.shot) break
            const pos = frames[j].players.find(x => x.id === p.id)?.xy
            if (!pos) break
            points.push(pos)
          }
          if (points.length > 1) lines.push(`<polyline points="${points.join(' ')}" fill="none" stroke="${p.team===team?blue:red}" stroke-width=".4" stroke-linecap="round" opacity=".55"/>`)
        }
      }
      if (p.box && labels) {
        const [x,y,r] = mix(p.box,q?.box)
        tags.push(`<button tabindex="-1" aria-label="Track ${p.id}" data-id="${p.id}" class="pip ${p.team===team?'':'def'} ${selected===p.id?'active':''} ${f.handler===p.id?'has':''}" style="left:${(x+r)*50}%;top:${Math.max(8,y*100-1)}%">${p.id}</button>`)
      }
    }
    elements.push(...setters)
    paths.innerHTML = lines.join('')
    overlay.innerHTML = tags.join('')
    if (last !== f || oldShow !== showLast || oldTeam !== team) {
      missing = showLast ? lastSeen(frames,index,team) : []
      document.querySelector('#missing').hidden = !!f.matrix
      document.querySelector('#players-count').textContent = `${elements.length} mapped · ${f.players.filter(p=>!p.estimated).length} detected` +
        (missing.length ? ` · ${missing.length} last seen` : '')
      last = f
      oldTeam = team
      oldShow = showLast
    }
    markers.innerHTML = missing.join('') + elements.join('')
  }
}
