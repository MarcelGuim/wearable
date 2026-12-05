/* Offline visualization mapping only. Never used to issue motor commands. */
(function(root) {
  function quantile(values, q) {
    const a = [...values].sort((x,y)=>x-y), index=(a.length-1)*q;
    const lo=Math.floor(index), hi=Math.ceil(index);
    return a[lo]+(a[hi]-a[lo])*(index-lo);
  }
  function mapRows(rows, gain=1) {
    if (!Number.isFinite(gain) || gain < .5 || gain > 2) throw Error('Invalid visualization gain');
    const clean=rows.filter(r=>r.quality_ok);
    const limits=Array.from({length:5},(_,i)=>{
      const values=clean.map(r=>r.average_5s[i]);
      return values.length>=10 ? [quantile(values,.1),quantile(values,.9)] : [0,0];
    });
    let held=Array(5).fill(.15), previous=0;
    return rows.map(row=>{
      const step=.1*Math.min(.2,Math.max(0,row.time_s-previous));
      previous=row.time_s;
      if(row.quality_ok) held=held.map((old,i)=>{
        const [low,high]=limits[i];
        if(high-low < .01) return old; // Do not turn tiny variations into full travel.
        const unit=Math.max(0,Math.min(1,.5+gain*((row.average_5s[i]-low)/(high-low)-.5)));
        const target=.15+.5*unit;
        return Math.max(.15,Math.min(.65,Math.max(old-step,Math.min(old+step,target))));
      });
      return {...row,finger_curls:[...held]};
    });
  }
  const api={mapRows};
  if(typeof module!=='undefined') module.exports=api;
  else root.sessionMapping=api;
})(typeof window!=='undefined'?window:globalThis);
