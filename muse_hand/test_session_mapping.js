const assert=require('node:assert/strict');
const {mapRows}=require('./session_mapping.js');
const rows=Array.from({length:600},(_,i)=>({time_s:i/10,quality_ok:i>=50&&!(i>=300&&i<350),average_5s:[.2+.03*Math.sin(i/40),.25,.3+.04*Math.cos(i/60),.3+.05*Math.sin(i/30),.4+.03*Math.cos(i/35)]}));
for(const gain of [.5,1,2]) {
  const mapped=mapRows(rows,gain);
  let max=0,min=1;
  mapped.forEach((r,i)=>{
    r.finger_curls.forEach((v,f)=>{
      assert(v>=.15&&v<=.65);
      if(i) assert(Math.abs(v-mapped[i-1].finger_curls[f])<=.010001);
      if(i&&!r.quality_ok)assert.equal(v,mapped[i-1].finger_curls[f]);
    });
    assert.equal(r.finger_curls[1],.15);
    max=Math.max(max,r.finger_curls[0]);min=Math.min(min,r.finger_curls[0]);
  });
  assert(max-min>.2);
}
assert.throws(()=>mapRows(rows,NaN));
console.log('PASS: amplification bounds, visible range, flat-band suppression, quality holds, and ramp rate');
