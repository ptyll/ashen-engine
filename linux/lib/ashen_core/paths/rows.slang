// What the walk of paths.slang needs, made on the card from the rows OpenGL draws. A row is `wide` floats as
// VERTEX in renderer.py lays them out: place, normal, colour, finish, then more, with the shine of its own at 13.
// The same law as Along.gather of engine.py, which derives it on this side.

static const float THING = 1.0, SKIN_KIND = 2.0, EYE = 3.0, CLOTH = 4.0, MOUTH = 5.0;

struct Part
{
    uint first;             // row where the part starts, or corner for unroll
    uint count;
    uint wide;
    uint life;              // 0 plain, 1 skin, 2 eye, 3 hair, 4 cloth
    float3 origin;
    float pad0;
    float3 paint;           // what a picture and the numbers of a paint make of the colour
    float pad1;
};
uniform Part u;

StructuredBuffer<float> rows;
RWStructuredBuffer<float4> positions, normals, colours, others;
StructuredBuffer<uint> indices;
StructuredBuffer<float4> placed;            // the positions again, to read them in unroll
RWStructuredBuffer<float> corners;          // three floats for each corner, for the structures
StructuredBuffer<uint4> drawn;              // the layers of the G-buffer as OpenGL packed them
RWStructuredBuffer<uint4> taken;            // one of them, where paths.slang reads it

[shader("compute")]
[numthreads(64, 1, 1)]
void lay(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= u.count)
        return;
    uint r = u.first + id.x, o = r * u.wide;
    float3 p = float3(rows[o], rows[o + 1], rows[o + 2]);
    float3 n = float3(rows[o + 3], rows[o + 4], rows[o + 5]);
    float3 c = float3(rows[o + 6], rows[o + 7], rows[o + 8]);
    float x = rows[o + 9], y = rows[o + 10], z = rows[o + 11];
    float emission = max(rows[o + 13], 0.0);
    // Plain surfaces say their roughness and metal. A figure (z below zero) is rough as its part says.
    bool figure = z < 0.0, flesh = figure && z > -2.5;
    float rough = figure ? (flesh ? .48 : (z > -3.5 ? .6 : (z > -4.5 ? .08 : .85))) : clamp(x, 0.0, 1.0);
    float metal = figure ? 0.0 : clamp(y, 0.0, 1.0);
    float mirror = flesh ? .027 : .04;
    float kind = THING;
    if (u.life == 1)
    {
        bool mouth = x < 0.0 && (abs(z + 9.43) < .065 || abs(z + 2.43) < .065);
        kind = mouth ? MOUTH : SKIN_KIND;
        rough = mouth ? .2 : .48;
        metal = 0.0;
        mirror = mouth ? .05 : .027;
    }
    else if (u.life == 2)
    {
        kind = EYE;
        rough = .08;
        metal = 0.0;
        mirror = .027;
    }
    else if (u.life == 3)
    {
        n = 0.0;                             // the normal of a strand runs along it
        rough = .6;
        metal = 0.0;
        mirror = .04;
    }
    else if (u.life == 4)
    {
        kind = CLOTH;
        rough = .85;
        metal = 0.0;
        mirror = .03;
    }
    positions[r] = float4(p - u.origin, 0.0);
    normals[r] = float4(n, kind);
    colours[r] = float4(c * u.paint, rough);
    others[r] = float4(metal, emission, mirror, 0.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void unroll(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= u.count)
        return;
    uint corner = u.first + id.x;
    float3 p = placed[indices[corner]].xyz;
    if (!all(isfinite(p)))
        p = asfloat(uint3(0x7fc00000u));    // a triangle with a NaN is left out of the structure
    corners[3 * corner] = p.x;
    corners[3 * corner + 1] = p.y;
    corners[3 * corner + 2] = p.z;
}

// One layer of the G-buffer, bit for bit. With `life`, the places of surfaces move by `origin`.
[shader("compute")]
[numthreads(64, 1, 1)]
void take(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= u.count)
        return;
    uint4 v = drawn[u.first + id.x];
    if (u.life != 0 && asfloat(v.w) > 0.0)
        v.xyz = asuint(asfloat(v.xyz) + u.origin);
    taken[id.x] = v;
}
