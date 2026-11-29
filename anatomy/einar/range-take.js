// Camera blocking for the optional in-engine take. Impacts go through
// the ordinary firing path; the rigid-body solver determines the motion.
const ease=t=>t*t*(3-2*t);
const blend=(a,b,t)=>a.map((v,i)=>v+(b[i]-v)*ease(Math.max(0,Math.min(1,t))));
export function takeView(time){
  if(time<3.7){
    const t=time/3.7;
    return {at:blend([52,-55,1260],[58,-50,1260],t),eye:blend([1800,-5900,675],[2750,-5450,790],t),
      height:810-110*ease(t)};
  }
  const t=Math.max(0,Math.min(1,(time-5.0)/3.1));
  return {at:blend([150,-5,855],[-570,80,600],t),eye:blend([570,-6160,680],[1050,-5980,1070],t),
    height:2210-105*ease(t)};
}
export const takeLength=10.2;
