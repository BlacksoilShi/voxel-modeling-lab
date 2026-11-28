"""Attach explicit structure relationships and parameter provenance to the reference assembly."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];parts=json.loads((ROOT/'data/anatomy.json').read_text())['parts'];rig=json.loads((ROOT/'data/rig.json').read_text())
edges=[]
def edge(source,rel,target,evidence,solver):edges.append(dict(source=source,relation=rel,target=target,evidence=evidence,solver=solver))
for part in parts:
 for parent in part.get('partOf',[]):edge(part['id'],'part_of',parent,'BodyParts3D FMA part_of','membership')
for id,m in rig['muscles'].items():
 for rel,k in [('origin_on','origin'),('inserts_on','insertion')]:edge(id,rel,m[k][0],m[k][1],'fitted path endpoint')
for id in rig['muscles']:
 motor='FJ4240' if 'triceps' in next(p['name'].lower() for p in parts if p['id']==id) or id=='FJ1487M' else 'FJ4225'
 edge(id,'principally_innervated_by',motor,'major motor supply; brachialis may also receive radial contribution','reference relationship')
for a,b in [('FJ3479','FJ2216'),('FJ2216','FJ2219'),('FJ2219','FJ2242'),('FJ2219','FJ2258')]:
 edge(a,'continues_or_branches_to',b,'named left upper-limb arterial pathway','topology')
for id in ['FMA7333','FMA7383','FMA7337','FMA7370','FMA7371']:
 edge(id,'part_of','FMA7310' if id in ['FMA7370','FMA7371'] else 'FMA7309','BodyParts3D 3.0 lung lobes','respiratory displacement')
for a in ['FJ3277','FJ3286']:edge(a,'articulates_with','FJ3262','elbow complex','hinge')
for a in ['FJ4224','FJ4225','FJ4240','FJ4258']:edge(a,'glides_within','left arm soft tissue','observed nerve excursion; no individual slip measurements','passive arm field')
for a,b,c in [('brain','supported_by','CSF and meninges'),('cord','continuous_with','brainstem'),('FJ2813','rooted_in','scalp skin'),('heart','enclosed_by','pericardium'),('pericardium','attached_to','diaphragmatic central tendon'),('lung','slides_against','parietal pleura'),('jejunum and ileum','suspended_by','FJ3396'),('kidneys','supported_by','renal fascia and perirenal tissue')]:
 edge(a,b,c,'regional anatomical support',{'brain':'cranial frame','cord':'cervical transition','FJ2813':'scalp frame','lung':'respiratory displacement','pericardium':'partial respiratory displacement'}.get(a,'reference relationship'))
for a,b,via in [('systemic veins','RA','venous return'),('RA','RV','tricuspid'),('RV','PA','pulmonary valve'),('PA','PV','pulmonary resistance'),('PV','LA','pulmonary venous return'),('LA','LV','mitral'),('LV','SA','aortic valve'),('SA','systemic veins','systemic resistance')]:
 edge(a,'flows_to',b,via,'closed-loop pressure-flow')
(ROOT/'data/relations.json').write_text(json.dumps(edges,ensure_ascii=False,separators=(',',':')))
