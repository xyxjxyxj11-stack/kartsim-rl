// These relative imports point at the pinned KartSim client during the local build.
import {readFileSync} from 'node:fs'
import {KartEnv} from './kartenv'
import {RlEnv, buildTrackInfo} from './kartrl'
import {encodeAction} from './action-space'
import {loadRailRegistry} from './rail-config'

const [track, param, file] = process.argv.slice(2)
const shared = new KartEnv({
  track, trackId: "village_R01", param, laps: 2, kartItemId: 0,
  booster: false, speedGrade: 7, version: "国服", dualBoost: "assist",
  railConfig: await loadRailRegistry(track),
})
const driver = new RlEnv(shared, buildTrackInfo(shared), {
  repeat: 1, maxSteps: 16000, officialProb: 1, rng: () => 0.57, finishDriftGuard: false,
  finishAware: true,
})
const bytes = readFileSync(file)
let offset = 0
function block(n: number) {
  const x = new Float32Array(n)
  for (let i=0; i<n; i++) {
    x[i] = bytes.readFloatLE(offset)
    offset+=4
  }
  return x
}
const mean = block(82), variance = block(82)
function linear(n: number, m: number, nonlinear: boolean) {
  const w = block(n*m), b = block(m), y = new Float32Array(m)
  return (x:Float32Array) => {
    for (let row=0; row<m; row++) {
      let val = b[row]
      const k = row*n
      for (let j=0; j<n; j++) val+=w[k+j]*x[j]
      y[row] = nonlinear ? Math.tanh(val) : val
    }
    return y
  }
}
const f1=linear(82,256,true), f2=linear(256,256,true), f3=linear(256,13,false)
const input=new Float32Array(82)
function choose(x:Float32Array) {
  for (let j=0; j<x.length; j++) {
    input[j]=Math.max(-8,Math.min(8,(x[j]-mean[j])/(Math.sqrt(variance[j])+1e-6)))
  }
  const logits=f3(f2(f1(input)))
  const result:number[]=[]
  let first=0
  for(const n of [4,3,2,2,2]) {
    let best=0
    for(let i=1; i<n; i++) if(logits[first+i]>logits[first+best]) best=i
    result.push(best)
    first+=n
  }
  return result
}
driver.reset(true)
const env=driver.env
let pulses=0
const actions:number[]=[]
while (!driver.outcome && actions.length<16000) {
  const c=choose(driver.obs)
  actions.push(encodeAction(c))
  if (c[1]===0 && env.held.up) {
    // Both edges belong to this tick. Vehicle and race code are unchanged.
    env.acc.dispatch([{action:2,down:false},{action:2,down:true}],effect => (env as any).route(effect))
    pulses++
    c[1]=1
  }
  driver.step(encodeAction(c))
}
console.log(JSON.stringify({actions,pulses,done:env.done,rescues:env.rescues,ms:env.raceMs}))
