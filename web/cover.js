'use strict';
const coverEl=document.getElementById('cover');
const fieldCanvas=document.getElementById('field');
const coverSlider=document.getElementById('coverT');
const field=new FieldPlate(fieldCanvas);
let clockOn=!matchMedia('(prefers-reduced-motion: reduce)').matches;
let inView=true,rafId=0;
function plateFrame(time){
  rafId=0;
  if(inView&&!document.hidden){
    field.tick(time,clockOn);
    if(clockOn||field.redraw)rafId=requestAnimationFrame(plateFrame);
  }
}
function inkFrame(){if(!rafId)rafId=requestAnimationFrame(plateFrame);}
function updateClock(){
  const button=document.getElementById('fieldPause');
  button.setAttribute('aria-label',clockOn?'暂停封面动态':'播放封面动态');
  button.setAttribute('aria-pressed',String(clockOn));
  button.title=button.getAttribute('aria-label');
  inkFrame();
}
document.getElementById('fieldPause').onclick=()=>{clockOn=!clockOn;updateClock();};
updateClock();
new IntersectionObserver(entries=>{
  inView=entries[0].isIntersecting;
  if(inView)inkFrame();
}).observe(coverEl);
document.addEventListener('visibilitychange',inkFrame);
const motionPreference=matchMedia('(prefers-reduced-motion: reduce)');
motionPreference.addEventListener('change',event=>{
  if(event.matches){
    clockOn=false;
    updateClock();
  }
});
['pointermove','pointerdown','keydown'].forEach(name=>fieldCanvas.addEventListener(name,inkFrame));
window.addEventListener('resize',()=>{field.resize();inkFrame();});
function updatePlateUnits(){
  const val=Number(coverSlider.value),x=(val-Number(coverSlider.min))/(Number(coverSlider.max)-Number(coverSlider.min));
  document.getElementById('coverValue').textContent=val.toFixed(2);
  document.getElementById('filmScale').style.setProperty('--read',x);
}
coverSlider.addEventListener('input',()=>{
  updatePlateUnits();
  field.thermo(Number(coverSlider.value));
  inkFrame();
});
updatePlateUnits();
