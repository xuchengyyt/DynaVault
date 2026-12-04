"""Course annotations and passage measurements used only by the viewer and scoring."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Section:
    start: float
    end: float
    name: str
    marker: str
    color: str


class CircuitProgress:
    def __init__(self, course, stairs):
        self.finish = course.finish_x
        top = max(stairs, key=lambda row: row[3])
        self.sections = [
            Section(
                stairs[0][1],
                top[1],
                f"Stairs up  |  {100 * course.rise:.1f} cm/step",
                "UP",
                "#8bc2e0",
            ),
            Section(top[1], top[2], "Landing", "", "#8bc2e0"),
            Section(top[2], stairs[-1][2], "Stairs down", "DN", "#8bc2e0"),
        ]
        self.entered_roofs = set()
        self.missed_roofs = set()
        self.roof_pass_times = {}
        for b in course.boxes:
            if b.bottom:
                short = b.end - b.start < 0.5
                tag = ("S" if short else "L") + b.name.split("_")[-1]
                desc = f"{'Short bar' if short else 'Long roof'}  |  {100 * b.bottom:.0f} cm clear, {100 * (b.end - b.start):.0f} cm long"
                color = "#d3aa7c" if short else "#bc92d6"
            else:
                tag = f"{100 * b.top:g}"
                desc = f"Hurdle  |  {tag} cm high"
                color = "#79c3b5"
            self.sections.append(Section(b.start, b.end, desc, tag, color))

    def measure_roof(self, box, head_pos, radius, feet_xy, time):
        if box.name in self.roof_pass_times:
            return
        x, y, z = head_pos
        if box.start <= x <= box.end:
            if abs(y) + radius <= box.half_width and z < box.bottom:
                self.entered_roofs.add(box.name)
            else:
                self.missed_roofs.add(box.name)
        if (
            box.name in self.entered_roofs
            and box.name not in self.missed_roofs
            and x > box.end
            and all(
                f[0] > box.end + 0.12 and abs(f[1]) < box.half_width for f in feet_xy
            )
        ):
            self.roof_pass_times[box.name] = round(float(time), 3)

    def draw(self, draw, left, top, width, x):
        def screen(m):
            return left + width * min(max(m / self.finish, 0), 1)

        terrain = "Finish" if x >= self.finish else "Flat"
        base = top + 26
        draw.line((left, base, left + width, base), fill="#98a4aa")
        for s in self.sections:
            here = s.start <= x <= s.end
            if here:
                terrain = s.name
            x1, x2 = screen(s.start), screen(s.end)
            draw.rectangle(
                (x1, base - (7 if here else 4), max(x1 + 2, x2), base), fill=s.color
            )
            draw.text(((x1 + x2) / 2, base + 1), s.marker, anchor="mt", fill="white")
        if terrain == "Flat":
            ahead = next((s for s in self.sections if s.start > x), None)
            terrain += "  |  next " + (ahead.name if ahead else "finish")
        draw.text((left, top - 1), terrain, fill="white")
        px = screen(x)
        draw.polygon(
            ((px - 3, base - 12), (px + 3, base - 12), (px, base - 7)), fill="white"
        )
        draw.line((left + width, base - 6, left + width, base + 2), fill="#a7eeb4")
