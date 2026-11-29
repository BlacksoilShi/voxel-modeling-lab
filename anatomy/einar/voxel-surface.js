// Orthographic rays in millimetres. The colour normal may contain yarn/bump detail;
// the geometric plane is a separate attribute and never uses the shading normal.
export const vertex = `
uniform float pitch;
uniform vec2 viewport;
#ifdef CELL_QUAD
attribute vec3 cellCoord;
#endif
attribute vec3 ink;
attribute vec3 surface;
#ifdef LOCAL_PLANE
attribute vec3 planeCode;
varying vec4 plane;
#endif
#ifdef MECHANICAL_FIELD
attribute vec4 distanceLower;
attribute vec4 distanceUpper;
attribute vec4 normalA, normalB, normalC;
attribute vec4 colourA, colourB, colourC;
varying vec4 bottom, top;
varying mat3 normalGradient, colourGradient;
uniform bool reconstruct;
uniform float block;
#endif
varying vec3 rgb;
varying vec3 normalW;
varying vec3 centerView;
varying vec2 pixelCenter;

void main() {
#ifdef CELL_QUAD
    vec3 grid = cellCoord;
#else
    vec3 grid = position;
#endif
    centerView = (viewMatrix * vec4((grid + .5) * pitch, 1.)).xyz;
    gl_Position = projectionMatrix * vec4(centerView, 1.);
    pixelCenter = (.5 * gl_Position.xy + .5) * viewport;
    float diameter = max(2., ceil(1.733 * pitch * projectionMatrix[1][1] * viewport.y * .5) + 2.);
#ifdef CELL_QUAD
    gl_Position.xy += position.xy * diameter / viewport;
#else
    gl_PointSize = diameter;
#endif
    rgb = ink;
    normalW = surface;
#ifdef MECHANICAL_FIELD
    bottom = distanceLower / 64.;
    top = distanceUpper / 64.;
    normalGradient = mat3(vec3(normalA.w,normalB.xy),vec3(normalB.zw,normalC.x),normalC.yzw) / 127.;
    colourGradient = mat3(vec3(colourA.w,colourB.xy),vec3(colourB.zw,colourC.x),colourC.yzw) / 127.;
    if (reconstruct && block < .99) {
        normalW = normalA.xyz / 127.;
        rgb = (colourA.xyz + 128.) / 255.;
    }
#endif
#ifdef LOCAL_PLANE
    vec2 xy = planeCode.xy / 127.;
    vec3 n = vec3(xy, 1. - abs(xy.x) - abs(xy.y));
    n.xy += mix(vec2(1.), vec2(-1.), step(vec2(0.), xy)) * max(-n.z, 0.);
    plane = vec4(normalize(n), planeCode.z / 127.);
#endif
}`;

export const lighting = `
vec3 key = normalize(vec3(-.52,-.78,.85));
float k = max(0., dot(n,key));
float sky = .22 * (n.z * .5 + .5);
float rim = .32 * max(0., dot(n, normalize(vec3(.6,.8,.55))));
float spec = pow(max(0., dot(n, normalize(key+camRot[2]))), 44.);
gl_FragColor = vec4(albedo * pow(vec3(.31+sky+.98*k+rim), vec3(.45)) + gloss*spec, 1.);`;

export const fragment = `
uniform float pitch;
uniform float block;
uniform float fiber;
uniform float gloss;
uniform bool reconstruct;
uniform vec2 viewport;
uniform mat3 camRot;
uniform mat4 proj;
varying vec3 rgb;
varying vec3 normalW;
varying vec3 centerView;
varying vec2 pixelCenter;
#ifdef LOCAL_PLANE
varying vec4 plane;
#endif

#ifdef MECHANICAL_FIELD
varying vec4 bottom, top;
varying mat3 normalGradient, colourGradient;

float distanceAt(vec3 p) {
    vec3 u = clamp(p + .5, 0., 1.);
    vec4 sides = mix(bottom,top,u.z);
    return mix(mix(sides.x,sides.y,u.x),mix(sides.z,sides.w,u.x),u.y);
}

// Restrict the root search to the portion of this ray inside the occupied cell.
// The middle sample also catches rays entering and leaving on the same side.
bool surfaceHit(vec3 p, vec3 dir, float span, out float hit) {
    float a=0., b=span;
    float fa=distanceAt(p), fb=distanceAt(p+dir*b);
    if (fa*fb>0.) {
        float mid=.5*b, fm=distanceAt(p+dir*mid);
        if (fa*fm>0.) return false;
        b=mid;
        fb=fm;
    }
    for(int i=0;i<3;i++){
        float width=fa-fb;
        hit=mix(a,b,abs(width)>.000001?clamp(fa/width,0.,1.):.5);
        float value=distanceAt(p+dir*hit);
        if (abs(value)<.0001) break;
        if(fa*value<=0.) {b=hit;fb=value;} else {a=hit;fa=value;}
    }
    return true;
}
#endif

void main() {
    vec2 mmPerSample = 2. / (vec2(proj[0][0], proj[1][1]) * viewport);
    vec3 origin = camRot * vec3((gl_FragCoord.xy - pixelCenter) * mmPerSample, 0.);
    vec3 ray = -camRot[2];
    vec3 inv = 1. / (ray + vec3(1.e-8));
    vec3 a = (-vec3(pitch*.5) - origin) * inv;
    vec3 b = ( vec3(pitch*.5) - origin) * inv;
    vec3 lo = min(a,b), hi = max(a,b);
    float enter = max(lo.x, max(lo.y,lo.z));
    float leave = min(hi.x, min(hi.y,hi.z));
    if (enter > leave) discard;

#ifdef LOCAL_PLANE
    bool usePlane = reconstruct && block < .99 && plane.w >= -1.;
#ifdef MECHANICAL_FIELD
#ifdef BOUNDED_EDGES
    if (reconstruct && block < .99 && bottom.x <= -2.) discard;
#endif
    if (reconstruct && block < .99 && plane.w < -1.) discard;
    if (reconstruct && block < .99 && bottom.x > -2.) {
        // Cast in cell-local units to avoid loss of precision near grazing angles.
        float hit;
        vec3 entryPoint=(origin+ray*enter)/pitch;
        if (!surfaceHit(entryPoint,ray,(leave-enter)/pitch,hit)) discard;
        enter+=hit*pitch;
        usePlane=false;
    }
#endif
    if (usePlane) {
        // The narrow band stays inside the occupied box. Half a sample of
        // tolerance avoids cracks where adjacent fitted planes meet.
        float halfWidth = min(.35*pitch, .11*pitch + .5*mmPerSample.y);
#ifdef MECHANICAL_FIELD
        halfWidth = min(.15*pitch,.025*pitch+.2*mmPerSample.y);
#endif
        float slope = dot(ray, plane.xyz);
        float distance = dot(origin, plane.xyz) - plane.w*pitch;
        if (abs(slope) < .00001) {
            if (abs(distance) > halfWidth) discard;
        } else {
            float t0 = (-halfWidth-distance) / slope;
            float t1 = ( halfWidth-distance) / slope;
            enter = max(enter,min(t0,t1));
            if (enter > min(leave,max(t0,t1))) discard;
        }
    }
#endif
    vec4 clip = proj * vec4(centerView.xy, centerView.z-enter, 1.);
    gl_FragDepth = .5*clip.z+.5;
    vec3 cube = lo.x>max(lo.y,lo.z) ? vec3(-sign(ray.x),0,0) :
                (lo.y>lo.z ? vec3(0,-sign(ray.y),0) : vec3(0,0,-sign(ray.z)));
    vec3 strand = normalize(normalW+vec3(.0001));
    vec3 n = normalize(mix(strand,cube,block));
    vec3 albedo=rgb;
#ifdef MECHANICAL_FIELD
    if (reconstruct && block < .99) {
        vec3 local=clamp((origin+ray*enter)/pitch,vec3(-.5),vec3(.5));
        n=normalize(normalW+normalGradient*local+vec3(.000001));
        albedo=clamp(rgb+colourGradient*local,0.,1.);
    }
#endif
    if (fiber>.5 && block<.99) {
        vec3 v = camRot[2];
        vec3 radial = normalize(v-strand*dot(strand,v)+vec3(.0001));
        vec3 keyDir = normalize(vec3(-.52,-.78,.85));
        float highlights = pow(max(0.,1.-abs(dot(strand,normalize(keyDir+v)))),10.);
        gl_FragColor = vec4(rgb*(.66+.42*max(0.,dot(radial,keyDir)))+vec3(.085)*highlights,1.);
        return;
    }
    ${lighting}
}`;

// Colour targets contain display-encoded, opaque samples or transparent black.
// Resolve visibility first, then convert the covered samples back to straight RGBA.
export const resolveFragment = `
uniform sampler2D frame;
uniform sampler2D depth;
uniform vec2 viewport;
uniform float mmPerPixel;
uniform int aaMode;
varying vec2 tc;

vec3 linearColor(vec3 c) {
    return mix(c/12.92,pow((c+.055)/1.055,vec3(2.4)),step(vec3(.04045),c));
}
vec3 displayColor(vec3 c) {
    return mix(12.92*c,1.055*pow(c,vec3(1./2.4))-.055,step(vec3(.0031308),c));
}
vec4 coveredSample(vec2 uv) {
    vec4 s = texture2D(frame,uv);
    return vec4(linearColor(s.rgb)*s.a,s.a);
}
float contrast(vec4 c) { return dot(c.rgb,vec3(.2126,.7152,.0722))+.35*c.a; }
void main() {
    vec2 texel=1./viewport;
    vec2 anchor=tc;
    vec4 c;
    if (aaMode==2) {
        vec4 sum=vec4(0.);
        float nearest=1.;
        for(int y=0;y<2;y++) for(int x=0;x<2;x++) {
            vec2 uv=tc+(vec2(float(x),float(y))-.5)*texel;
            sum+=coveredSample(uv);
            float z=texture2D(depth,uv).r;
            if (z<nearest) { nearest=z; anchor=uv; }
        }
        if(sum.a==0.) {gl_FragColor=vec4(0.);return;}
        c=vec4(displayColor(sum.rgb/sum.a),sum.a*.25);
    } else if (aaMode==1) {
        // Screen-space fallback for targets too large for four independent rays.
        vec4 m=coveredSample(tc);
        vec4 l=coveredSample(tc-vec2(texel.x,0.)), r=coveredSample(tc+vec2(texel.x,0.));
        vec4 b=coveredSample(tc-vec2(0.,texel.y)), t=coveredSample(tc+vec2(0.,texel.y));
        float dx=abs(contrast(l)-contrast(r)), dy=abs(contrast(b)-contrast(t));
        float w=.40*smoothstep(.035,.35,max(dx,dy));
        vec4 s=mix(m,dx>dy?(l+r)*.5:(b+t)*.5,w);
        if(s.a==0.) {gl_FragColor=vec4(0.);return;}
        c=vec4(displayColor(s.rgb/s.a),s.a);
    } else {
        c=texture2D(frame,tc);
        if(c.a==0.) {gl_FragColor=c;return;}
    }
    float z=texture2D(depth,anchor).r, occ=0.;
    for(int i=0;i<8;i++) {
        float angle=(float(i)+.25)*.785398;
        vec2 dir=vec2(cos(angle),sin(angle));
        for(int j=0;j<3;j++) {
            float radius=3.*pow(2.7,float(j));
            vec2 offset=dir*max(1.,radius/mmPerPixel)*texel;
            float a=(z-texture2D(depth,anchor+offset).r)*14999.;
            float b=(z-texture2D(depth,anchor-offset).r)*14999.;
            float horizon=max(a,0.)-max(-b,0.);
            occ+=smoothstep(radius*.08,radius*.9,horizon)*(1.-smoothstep(radius*2.,radius*6.,a));
        }
    }
    gl_FragColor=vec4(c.rgb*(1.-.68*occ/24.),c.a);
}`;
