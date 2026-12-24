import {$, film} from './ui.js'
import {drawFloor} from './court.js'

export function setupCalibration(apply) {
  const dialog = $('calibration'), photo = $('photo'), floor = $('floor')
  const canvas = photo.querySelector('canvas'), svg = floor.querySelector('svg')
  drawFloor(svg,'reference')
  const image = [], court = []
  const redraw = () => {
    dialog.querySelectorAll('.dot').forEach(p => p.remove())
    const mark = (node,i,x,y) => {
      const dot = document.createElement('b')
      dot.className='dot'
      dot.style.left=x+'%'
      dot.style.top=y+'%'
      dot.textContent=i+1
      node.append(dot)
    }
    image.forEach(([x,y],i)=>mark(photo,i,x*100,y*100))
    court.forEach(([x,y],i)=>mark(floor,i,x+3,(y+3)/56*100))
    $('cal-status').textContent = `${court.length} pairs · Select point ${court.length+1} on the ${image.length===court.length?'film':'court'}.`
    $('apply').disabled = court.length<4 || image.length!==court.length
    $('unpoint').disabled = !image.length
  }
  $('calibrate').onclick = () => {
    film.pause()
    image.length = court.length = 0
    canvas.width = film.videoWidth
    canvas.height = film.videoHeight
    photo.style.aspectRatio = canvas.width+'/'+canvas.height
    canvas.getContext('2d').drawImage(film,0,0)
    dialog.showModal()
    redraw()
  }
  photo.onclick = e => {
    if (image.length!==court.length) return
    const rect = canvas.getBoundingClientRect()
    image.push([(e.clientX-rect.left)/rect.width,(e.clientY-rect.top)/rect.height])
    redraw()
  }
  floor.onclick = e => {
    if (image.length===court.length) return
    const point = new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse())
    if (point.x < -1 || point.x > 95 || point.y < -1 || point.y > 51) return
    court.push([Math.max(0,Math.min(94,point.x)), Math.max(0,Math.min(50,point.y))])
    redraw()
  }
  $('unpoint').onclick = () => {
    if (image.length === court.length) court.pop()
    else image.pop()
    redraw()
  }
  $('apply').onclick = async () => {
    $('apply').disabled = true
    try {
      await apply({image,court})
      dialog.close()
    } catch (error) {
      $('cal-status').textContent = error.message
      $('apply').disabled = false
    }
  }
}
