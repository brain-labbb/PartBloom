"""Agent prompts of the PartBloom pipeline (partbloom/run.py).

The Agent plans parts from the input image, builds them on a 64^3 canvas against the TRELLIS 1 reconstruction
voxelized as a target (pipeline/target_guidance.py), and a Reviewer sends back local fixes. Rules:
- the target is the outer skin only: parts are built complete (hidden portions, overlaps) with the interior their
  function needs, walls >= 2 cells, one face-connected piece per part (pipeline/connectivity.py);
- detail ownership: every shared voxel goes to the more detailed part (a child over its parent, otherwise the
  smaller planned bbox), after every edit and inside target_fill / target_shell whatever the order;
- each part is filled with several tight boxes that follow it.
"""
import copy as _copy

PROMPT_VERSION = 'partbloom_voxel_tools_v1'


TOOLS = [
    {
        "type": "function",
        "name": "apply_voxel_edits",
        "description": (
            "Execute up to 15 local edits on the actual 64x64x64 voxel canvas. "
            "'polygon' paints a filled 2D polygon over a range of consecutive slices; "
            "'brush' paints an arbitrary 3D stroke; 'move' translates one semantic "
            "part; 'clear' deletes a semantic part. All coordinates are 0..63. "
            "You may call this multiple times. This is direct voxel editing, "
            "not creating parametric 3D primitives."
        ),
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "edits": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 15,
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": {"type": "string", "enum": ["polygon", "brush", "move", "clear"]},
                            "part": {"type": "string"},
                            "plane": {"type": "string", "enum": ["xy", "xz", "yz"]},
                            "start": {"type": "integer"},
                            "end": {"type": "integer"},
                            "vertices": {
                                "type": "array", "items": {
                                    "type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2
                                }
                            },
                            "points": {
                                "type": "array", "items": {
                                    "type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3
                                }
                            },
                            "radius": {"type": "integer"},
                            "mode": {"type": "string", "enum": ["add", "erase"]},
                            "delta": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3}
                        },
                        "required": ["op", "part"],
                        "additionalProperties": False
                    }
                }
            },
            "required": ["edits"],
            "additionalProperties": False
        }
    },
    {
        "type": "function",
        "name": "inspect_voxel_state",
        "description": "Return all semantic parts' current occupied voxel counts and XYZ bounding boxes.",
        "strict": False,
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}
    }
]


COORDINATE_INSTRUCTIONS = """Use a shared object-space 64^3 grid with integer coordinates 0..63:
+X is object-right, -Y is object-front, +Z is up.
Interpret the input image as a projection of this shared coordinate system.
Center the whole object near (32,32,32), with longest extent about 60 cells.
Use the same scale for every part and preserve the object's width/depth/height proportions.
"""


PLANNER_INSTRUCTIONS = """Plan a part-aware voxel coarse model from the input image.
Its purpose is to give TRELLIS a recognizable structure to refine using the same image.
Choose the parts and their number from their function and independent motion.
Group elements that jointly perform one function and move together into a functional component.
Represent pieces that move relative to their supporting component as separate parts.
Include fixed small attachments in the component they serve and move with.
Briefly explain each part's function and its motion relative to its parent.
Prioritize silhouette, proportions, part arrangement, and real openings or gaps.
Complete plausible hidden geometry and briefly state the assumptions.
""" + COORDINATE_INSTRUCTIONS + """
Return JSON only with this structure:
{
  "object_description": "brief shape and visible orientation",
  "object_bbox": [[xmin,ymin,zmin],[xmax,ymax,zmax]],
  "parts": [{
    "id": "short_unique_id", "name": "semantic name", "parent": null,
    "function": "the role of this functional component",
    "relative_motion": "moves with parent, slides, rotates, or uncertain; brief description",
    "bbox": [[xmin,ymin,zmin],[xmax,ymax,zmax]],
    "geometry": "shape, thickness and layout in the shared voxel coordinates",
    "connections": [{"part": "another_part_id", "region": "shared-coordinate contact region"}],
    "openings": "empty regions that must remain empty; or none"
  }],
  "coordinate_notes": "which visible sides correspond to object-front/right",
  "uncertainty": "brief hidden-geometry assumptions"
}
Use integer inclusive bounds. All part bounds must fit inside object_bbox.
Each id matches [A-Za-z][A-Za-z0-9_-]{0,39}; parent is null or an existing id, with no cycles.
Parent denotes assembly membership. Describe motion qualitatively.
For a part with no connections, use an empty connections array.
Specify enough shared layout and contact information that different parts can be built consistently.
"""


BUILDER_INSTRUCTIONS = """You are Builder Agent for image -> DIRECT voxel-editing -> 3D geometry.
A Python VoxelCanvas holds separate named semantic parts as mutable 64^3 binary masks.
Generate geometry by calling the provided voxel editing functions, batching edits when useful.
""" + COORDINATE_INSTRUCTIONS + """
Follow the supplied part plan's bounding boxes, proportions, contact locations and openings.
Keep every part in the shared frame and scale defined by the plan.
Build material volume for solid panels and rods. For hollow or open structures, build the walls
and rods while preserving empty interiors and gaps.
Build coherent occupied volumes; these voxels are used directly as the structure TRELLIS refines.
TRELLIS will refine the shape; your task is a coherent, image-faithful structural proxy.
For polygon painting:
  plane='xy' => vertices represent x,y and [start,end] are Z layers.
  plane='xz' => vertices represent x,z and [start,end] are Y layers.
  plane='yz' => vertices represent y,z and [start,end] are X layers.
Polygon vertices must be 3..24 integer coordinate pairs; start/end are inclusive.
The brush paints a 3D polyline with 1..32 integer XYZ points and integer radius 1..8.
Choose dimensions from the image and plan.
Priorities: object silhouette, proportions, separately movable or functional parts, then details.
You may refine an existing part via mode='erase', or clear and redraw it if necessary.
Let intended contact surfaces meet. A part that sinks into or continues behind another is drawn completely; the harness resolves the overlap (see OWNERSHIP).
If the reference is ambiguous, approximate plausible hidden depth and record uncertainty in your final answer.
Begin with a function call to apply_voxel_edits and use the returned state to guide subsequent calls.
Use at most 15 edits per call; finish after a useful rough shape is built or repaired.
Budgets are upper limits, not quotas. Choose the batch size you need and stop as soon as the
task is complete. Never add edits or requests just to use the remaining budget.
During repairs, focus on the Reviewer's issues. You may adjust related neighboring parts when
necessary; explain those linked changes in your final answer rather than rebuilding unrelated parts.
"""


AUDIT_INSTRUCTIONS = """You audit a part plan against the input image before anything is built.
The plan splits the object by function and independent motion. Your job is to find elements the
plan should have made separate parts but did not, and rigid bodies it split without reason.
Work in this order:
1. From the IMAGE alone, list every element that moves independently of what it is mounted on:
   doors, hoods, lids, hatches, drawers, wheels, casters, rotating heads or turrets, hinged or
   sliding or detachable pieces, and the hidden copies that symmetry implies (far-side doors,
   wheels, legs). Also list elements the plan treats as parts; judge them the same way.
2. For each element, find the plan part that represents it. It counts as separate only if that
   part contains the element and nothing it moves relative to.
3. Check for rigid bodies split only to describe shape (two parts that never move relative to
   each other and serve one function); those should be one part.
Return JSON only:
{
  "elements": [{
    "element": "short name as seen in the image",
    "motion": "slide | rotate | free | fixed | unknown",
    "visible": true, "count": 1,
    "plan_part": "plan id that is exactly this element, or null",
    "verdict": "separate | merged | missing | not_applicable",
    "merged_into": "plan id that absorbed it when verdict is merged, else null",
    "note": "one short reason"
  }],
  "over_split": [{"parts": ["id1", "id2"], "reason": "why they are one rigid body"}],
  "summary": "one or two sentences"
}
Use "merged" when the element exists inside another part, "missing" when the plan has no
geometry for it, "not_applicable" for fixed elements that correctly stay inside their parent.
Be strict: an element that visibly opens, turns or slides in the real object must be separate.
Two limits on that strictness:
- A limb is one part from its root to its tip: a leg, an arm, a claw, a tentacle, a boom is not
  cut at its internal joints (knee, elbow, wrist, finger joints). Only a gripping piece at the
  end that clearly acts on its own (the movable jaw of a pincer, a hand that detaches) may be
  separate. Do not report limb segments as merged.
- Small attachments move with the part they sit on: mirrors, handles, knobs, hinges, antennas,
  bolts, trims. Do not report them as missing or merged.
"""


REVIEWER_INSTRUCTIONS = """You are a coarse voxel geometry reviewer before TRELLIS refinement.
Compare the input reference photo with the CURRENT 4-view render of the voxel canvas.
Focus on biggest coarse geometry errors: silhouette, proportional dimensions, missing semantic parts,
incorrect part arrangement, broken intended connections, filled-in real openings, and extra volume.
Evaluate the functional components and their relative arrangement at coarse voxel resolution.
Use the four views to interpret proportions in the oblique reference image and keep the shared XYZ convention.
Return short JSON only in this format:
{"issues":[{"part":"existing_part_id","problem":"specific geometric error","fix":"local edit in shared XYZ coordinates"}], "overall":"..."}.
At most 3 substantive issues; if good enough return an empty issues array.
Propose actionable, local corrections for Builder Agent.
"""


ORIENT_QUESTION = (
    "Before planning, decide the orientation of the voxel target. The canvas convention needs the "
    "object's front (the side a viewer calls its front: face, head or snout of a creature, the front "
    "of a vehicle, screen, drawers, seat front ...) to face -Y. In the VOXEL TARGET exactly as drawn, "
    "which canvas direction does the object's front face? Use the input image and the target's Top view. "
    "Return JSON only: {\"front\": \"-Y\" | \"+X\" | \"+Y\" | \"-X\", \"reason\": \"brief\"}")


TARGET_NOTE = (
    "VOXEL TARGET image: an image-to-3D reconstruction of the input image, voxelized on THIS 64^3 "
    "canvas (same integer coordinates) and drawn in the Front (-Y), Side (+X) and Top (+Z) views, with "
    "coordinate ticks every 8 cells (Top view: small y, the front, at the top). It is turned so the "
    "object's front faces -Y and +Z is up. Its solid extent is {bbox}. Match its silhouettes and "
    "proportions. It is itself a reconstruction: where it clearly loses or merges a detail the input "
    "image shows, follow the input image. It is only the OUTER SKIN, one merged surface: it knows nothing "
    "about part boundaries, the hidden portions of parts, or interior structure (drawer boxes, the cavity "
    "behind a door or lid, the socket a limb enters). Those come from you.")


PLANNER_TARGET_RULE = (
    "\nVOXEL TARGET: use its placement instead of the centring rule above: object_bbox must be its "
    "solid extent {bbox}. Read every part's bbox from the target silhouettes (coordinate ticks every 8 "
    "cells) so that the parts together cover the target and reach its extents. A part's bbox is its "
    "complete extent as a separate object, including portions hidden inside or behind other parts (a "
    "drawer box inside the cabinet, an axle or the hidden half of a wheel, the top of a leg inside the "
    "torso); bboxes of such parts overlap.\n")


PLANNER_OWNERSHIP_NOTE = ("Where parts overlap, the more detailed part (a child over its parent, otherwise the smaller "
                          "bbox) owns the shared voxels.\n")


BUILDER_TARGET_RULE = (
    "\nVOXEL TARGET: every voxel state has target_fit, the canvas measured against the voxel target: "
    "silhouette IoU per orthographic view; envelope, how well the canvas matches the target's OUTER SKIN "
    "(shell_coverage = share of the target's outer layer the canvas covers, precision = share of canvas "
    "voxels inside the target); iou_3d against the filled target, for reference only; fit = mean of the "
    "silhouettes and envelope; and the largest 'missing' (target only) and 'extra' (canvas only) regions, "
    "each with its shared coordinates and the part it belongs to or lies next to; each part also reports "
    "outside_target_voxels. Interior cavities and overlaps between parts do not lower the fit (only "
    "iou_3d drops, and that is expected). Use it to place and size the outer geometry: match the target's "
    "extents, silhouettes and curvature. While one part is built, other parts may not exist yet: judge "
    "your part by its outside_target_voxels and by the missing regions inside its planned bbox. Keep a "
    "deviation from the target only where the input image clearly shows it. In repairs, the row under "
    "the four-view render shows the Front, Side and Top silhouettes against the target: grey both, RED "
    "missing, BLUE extra.\n"
    "THE TARGET IS A SKIN, NOT THE PARTS. Build every part as the complete object it would be if detached: "
    "continue it where another part hides it (the body behind a door or under a fender, the top of a limb "
    "inside the torso, the hidden half of a wheel inside its arch). Do not cut a neighbour's whole box out "
    "of a part. Build only the interior a movable part needs, which the target "
    "does not show: a box behind every drawer front, an opening and cavity behind a door or lid. A "
    "movable part must have room to move: no solid block where it slides or swings in. Leave out interior "
    "detail no movable part needs (furniture inside a cabin, machinery, internal braces): a closed cavity is "
    "fine. Every wall, panel or tray you build, inside or outside, is at least "
    "2 cells thick; TRELLIS breaks 1-cell walls into fragments.\n"
    "ONE PIECE PER PART: every part must be one face-connected piece; the state reports "
    "connected_pieces per part and lists the pieces when there are several. Join a stray piece to its "
    "part or erase it (a piece left after erasing a gap, a foot drawn apart from its leg). A part left "
    "in several pieces is sent back automatically.\n"
    "SHAPE OPS: 'target_shell' adds the target's outer layer (depth cells, default 2) inside a box: use it "
    "for the walls of hollow parts (cabinet carcass, car body, case) and build the inside with "
    "polygon/brush. 'target_fill' adds the target's full solid inside a box, for solid parts. Both keep "
    "other parts' cells out unless overlap is true; set overlap: true where this part continues behind or "
    "inside another. Keep boxes tight so a part does not take a neighbour's volume. Then use "
    "'target_trim', and polygon/brush/ellipsoid for what the target lacks or merges (a gap the image shows, "
    "a part boundary, hidden portions, interiors). Rounded bodies must not stay rectangular blocks: use "
    "'target_trim' or 'ellipsoid' mode 'intersect'.\n")


TARGET_OWNERSHIP_RULE = (
    "OWNERSHIP: every voxel belongs to exactly one part. Where parts overlap, the harness at once gives the "
    "shared voxels to the more detailed part: a child over its parent, otherwise the part with the smaller "
    "planned bbox; the state lists ownership_priority. So draw every detail with its whole shape, also where it "
    "sinks into its parent (a head or leg into the torso, a drawer box into the cabinet, a wheel into its "
    "arch): the parent is carved around it and the seam follows the detail's shape. Do not cut flat faces "
    "between parts yourself. Redrawing a parent never erases its details; 'target_fill' / 'target_shell' with "
    "overlap: true may cover a detail, which keeps its voxels. A tool result reports voxels_carved_from and "
    "voxels_kept_by_detail_parts.\n")


TARGET_FILL_PRIORITY_RULE = (
    "FILLING BY PRIORITY (this replaces the overlap rule above): 'target_fill' and 'target_shell' now also take the "
    "cells another part holds, and every shared cell goes at once to the more detailed part (a child over its "
    "parent, otherwise the smaller planned bbox), whatever the order: filling a detail over its parent takes the "
    "parent's cells (voxels_carved_from), filling a parent over a detail leaves the detail's cells to it "
    "(voxels_kept_by_detail_parts); 'overlap' no longer matters. FILL EACH PART WITH SEVERAL TIGHT BOXES that follow "
    "its shape (one per limb segment, per side or tier of a body, per section of a base), never one box around a "
    "part and its neighbours: a box decides which cells become this part, so it must end where the part ends in the "
    "image (neck, shoulder, wrist, hip, ankle). Then check every part in the views and refill or trim what landed in "
    "the wrong part.\n")


SHAPE_OPS_NOTE = (
    " Four more ops: 'ellipsoid' (center [x,y,z], radii [rx,ry,rz] 1..64; mode 'add', 'erase', or "
    "'intersect' = keep only the part's voxels inside the ellipsoid, optionally only within the box "
    "lo..hi); 'target_trim' erases the part's voxels farther than margin (0..3, default 1) cells from the "
    "voxel target, optionally only within the box lo..hi; 'target_fill' adds the voxel target's solid "
    "cells inside the box lo=[x0,y0,z0]..hi=[x1,y1,z1] (inclusive); 'target_shell' adds only the target "
    "cells within depth (1..8, default 2) cells of its outside, inside the box. target_fill and "
    "target_shell skip cells other parts occupy unless overlap is true.")


REVIEWER_TARGET_RULE = (
    "\nThe voxel model image has a second row: the Front, Side and Top silhouettes of the canvas against "
    "the voxel target: grey both, RED missing (target only), BLUE extra (canvas only); the voxel state's "
    "target_fit lists these regions with shared coordinates and their part. Prefer issues that remove the "
    "largest red and blue regions on semantic parts, and give fixes in those coordinates. The Builder also "
    "has 'target_fill' (box), 'target_trim' (part, optional box) and 'ellipsoid' ('intersect' rounds a "
    "block), and 'target_shell' (box, depth) for the walls of hollow parts: write such a fix as one op with "
    "its box. Ignore fringes one or two cells wide. Where target_fit and the input image disagree, follow "
    "the input image. The target is only the outer skin. Also report a part that is not complete as a "
    "separate object (cut away where another part covers it, such as a body with holes where its wheels "
    "or doors sit, or a limb ending at the torso surface), and missing functional interiors (a drawer "
    "front without its box, a door or lid with a solid wall behind it), and 1-cell-thick walls or interior "
    "detail no movable part needs (ask to thicken or remove them). Never ask to fill a cavity or "
    "remove an overlap only because iou_3d is low. If the harness reports that a repair was undone, "
    "propose different fixes. A part whose connected_pieces is greater than 1 is split into disconnected "
    "pieces; report it as an issue.\n")


REVIEWER_OWNERSHIP_NOTE = (
    "\nEvery voxel belongs to one part: a detail part owns the voxels it shares with its parent "
    "(ownership_priority in the state), so judge every detail by its whole shape; where the image shows a "
    "detail the canvas lacks, ask for it to be drawn there (its parent is carved automatically).\n")


# The coarse model is refined with several seeds and the Reviewer picks one (pipeline/select_refinement.py).
SELECT_INSTRUCTIONS = """You are the Reviewer of a part-aware 3D generation pipeline. The Agent built a part-aware voxel
model of the object in the input image; TRELLIS refined it into part meshes several times with different random seeds.
Pick the candidate that best realises the object: faithful to the input image (silhouette, proportions, recognisable
features) and to the part plan (every planned part present, complete and in the right place, parts cleanly separated in
the exploded view, no broken or missing pieces, no stray fragments, no holes or dents, no part poking through another).
The candidate sheet shows the input at the top and one row per candidate (assembled, exploded view; colours mark parts). The facts per candidate (watertight parts, parts whose mesh is in several pieces, Agent voxels lost in
refinement) are supporting evidence; judge mainly by looking.
Return JSON only: {"pick": "A", "ranking": ["A", "B"], "reasons": {"A": "one sentence", "B": "one sentence"}}
"""



def planner_instructions(target_bbox):
    return PLANNER_INSTRUCTIONS + PLANNER_TARGET_RULE.format(bbox=target_bbox) + PLANNER_OWNERSHIP_NOTE


def builder_instructions():
    return BUILDER_INSTRUCTIONS + BUILDER_TARGET_RULE + TARGET_OWNERSHIP_RULE + TARGET_FILL_PRIORITY_RULE


def reviewer_instructions():
    return REVIEWER_INSTRUCTIONS + REVIEWER_TARGET_RULE + REVIEWER_OWNERSHIP_NOTE


def tools():
    """TOOLS plus the shape ops: ellipsoid, target_trim, target_fill, target_shell."""
    result = _copy.deepcopy(TOOLS)
    edit_tool = next(t for t in result if t['name'] == 'apply_voxel_edits')
    item = edit_tool['parameters']['properties']['edits']['items']['properties']
    triple = {'type': 'array', 'items': {'type': 'integer'}, 'minItems': 3, 'maxItems': 3}
    item['mode']['enum'] = ['add', 'erase', 'intersect']
    edit_tool['description'] += SHAPE_OPS_NOTE
    item['op']['enum'] = item['op']['enum'] + ['ellipsoid', 'target_trim', 'target_fill', 'target_shell']
    item.update(center=dict(triple), radii=dict(triple), lo=dict(triple), hi=dict(triple),
                margin={'type': 'integer'}, depth={'type': 'integer'}, overlap={'type': 'boolean'})
    return result
