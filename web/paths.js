import {frameAt} from './court.js'

const observed = (f,id) => f.players.find(p=>p.id===id && p.xy && !p.estimated)
const continuous = (a,b) => a.shot===b.shot && b.t-a.t<=.25

// A thin white edge keeps the dots visible across painted lines and in SVG exports.
function dots(a,b) {
  const shape = `points="${a} ${b}" fill="none" stroke-linecap="round" stroke-dasharray=".01 1.42"`
  return `<polyline ${shape} stroke="white" stroke-width=".96"/>
    <polyline ${shape} stroke="#cb4a05" stroke-width=".72"/>`
}

// Match the marker's interpolation for manually entered times between samples.
function position(frames,id,time) {
  const i = frameAt(frames,time), f = frames[i], next = frames[i+1]
  const p = observed(f,id)
  if (!p || !next || time===f.t || !continuous(f,next)) return p?.xy
  const q = observed(next,id)
  if (!q || q.team!==p.team) return p.xy
  return p.xy.map((v,k)=>v+(q.xy[k]-v)*(time-f.t)/(next.t-f.t))
}

export function passTrace({frames,offense},event) {
  const [from,to] = event.actors
  const start = event.start, first = frameAt(frames,start)
  const passer = observed(frames[first],from)
  if (!passer || !to || from===to || event.end<=start) return null
  let end = event.end
  for (let i=first; i<frames.length && frames[i].t<=end; i++) {
    const f = frames[i]
    if (i>first && !continuous(frames[i-1],f)) return null
    const team = offense ?? f.offense
    if (team!=null && team!==passer.team) return null
    // Suggested passes may end at a later confirmation of control.
    // Keep explicit timing when a coach has edited the action.
    if (event.source!=='manual' && f.t>start && f.handler===to && !f.inferred) {
      end = f.t
      break
    }
  }
  if (observed(frames[frameAt(frames,end)],to)?.team!==passer.team) return null
  const a = position(frames,from,start), b = position(frames,to,end)
  const line = dots(a,b)
  return {end, draw(time) {
    const progress = (time-start)/(end-start)
    const [x,y] = a.map((v,k)=>v+(b[k]-v)*progress)
    return `<g class="pass-path"><title>Pass #${from} to #${to} · Estimated flight</title>
      ${line}
      <circle cx="${x}" cy="${y}" r=".82" fill="#ee6609" stroke="white" stroke-width=".25"/></g>`
  }}
}
