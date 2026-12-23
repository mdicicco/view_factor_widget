"""
Radiation View Factor Calculator using Monte Carlo Ray Tracing
A pygame applet for creating shapes and computing view factors between them.
Supports: Polygons, Circles, and Infinite Half-Planes
"""

import pygame
import math
import random
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Protocol
from abc import ABC, abstractmethod

# Initialize pygame
pygame.init()

# Colors - Dark theme with warm accents
BG_COLOR = (18, 18, 24)
GRID_COLOR = (35, 35, 45)
SHAPE1_COLOR = (255, 107, 107)  # Coral red
SHAPE1_FILL = (255, 107, 107, 40)
SHAPE2_COLOR = (78, 205, 196)  # Teal
SHAPE2_FILL = (78, 205, 196, 40)
VERTEX_COLOR = (255, 255, 255)
TEXT_COLOR = (220, 220, 230)
BUTTON_COLOR = (55, 55, 75)
BUTTON_HOVER = (75, 75, 100)
BUTTON_ACTIVE = (100, 180, 100)
BUTTON_SELECTED = (80, 130, 180)
SLIDER_BG = (40, 40, 55)
SLIDER_FILL = (255, 183, 77)  # Amber
RAY_SPACE = (100, 100, 120, 60)
RAY_HIT = (255, 200, 87, 120)
RAY_INTERNAL = (180, 80, 80, 60)
HALFPLANE_FILL = (255, 107, 107, 20)

# Screen dimensions
CANVAS_SIZE = 600
PANEL_WIDTH = 280
SCREEN_WIDTH = CANVAS_SIZE + PANEL_WIDTH
SCREEN_HEIGHT = 680  # Taller to fit all UI elements

# Fonts
pygame.font.init()
try:
    FONT_TITLE = pygame.font.SysFont("Menlo", 18, bold=True)
    FONT_MAIN = pygame.font.SysFont("Menlo", 14)
    FONT_SMALL = pygame.font.SysFont("Menlo", 12)
except:
    FONT_TITLE = pygame.font.Font(None, 22)
    FONT_MAIN = pygame.font.Font(None, 18)
    FONT_SMALL = pygame.font.Font(None, 16)


class Shape(ABC):
    """Abstract base class for all shapes."""
    
    @abstractmethod
    def is_complete(self) -> bool:
        """Return True if shape is fully defined."""
        pass
    
    @abstractmethod
    def get_perimeter_points(self, num_points: int) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
        """Get sample points with outward normals for ray casting."""
        pass
    
    @abstractmethod
    def ray_intersect(self, origin: Tuple[float, float], direction: Tuple[float, float]) -> Optional[Tuple[float, float, float]]:
        """
        Find intersection of ray with this shape.
        Returns (x, y, t) where t is distance along ray, or None.
        """
        pass
    
    @abstractmethod
    def draw(self, screen: pygame.Surface, color: Tuple[int, int, int], 
             fill_color: Tuple[int, int, int, int], in_progress: bool = False,
             selected_point: int = -1):
        """Draw the shape on screen. selected_point highlights that control point."""
        pass
    
    @abstractmethod
    def get_control_points(self) -> List[Tuple[float, float]]:
        """Return list of editable control points."""
        pass
    
    @abstractmethod
    def set_control_point(self, index: int, pos: Tuple[float, float]) -> None:
        """Update a control point at the given index."""
        pass
    
    def find_control_point_at(self, pos: Tuple[float, float], radius: float = 10) -> int:
        """Find control point near pos. Returns index or -1 if none found."""
        for i, cp in enumerate(self.get_control_points()):
            dx = pos[0] - cp[0]
            dy = pos[1] - cp[1]
            if dx*dx + dy*dy <= radius*radius:
                return i
        return -1


@dataclass
class Polygon(Shape):
    vertices: List[Tuple[float, float]] = field(default_factory=list)
    
    def is_complete(self) -> bool:
        return len(self.vertices) >= 3
    
    def get_edges(self) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
        """Return list of edges as (start, end) tuples."""
        if len(self.vertices) < 2:
            return []
        edges = []
        for i in range(len(self.vertices)):
            edges.append((self.vertices[i], self.vertices[(i + 1) % len(self.vertices)]))
        return edges
    
    def get_perimeter_points(self, num_points: int) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
        """Get evenly distributed points along perimeter with outward normals."""
        if len(self.vertices) < 3:
            return []
        
        edges = self.get_edges()
        edge_lengths = []
        total_length = 0
        
        for start, end in edges:
            length = math.sqrt((end[0] - start[0])**2 + (end[1] - start[1])**2)
            edge_lengths.append(length)
            total_length += length
        
        if total_length == 0:
            return []
        
        # The winding order says which side of every edge is outside. Pointing
        # away from the center instead fails on the inner edges of concave shapes.
        signed_area = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in edges)
        outward = 1.0 if signed_area > 0 else -1.0
        
        points = []
        for _ in range(num_points):
            target_dist = random.uniform(0, total_length)
            cumulative = 0
            
            for i, (start, end) in enumerate(edges):
                if cumulative + edge_lengths[i] >= target_dist:
                    t = (target_dist - cumulative) / edge_lengths[i] if edge_lengths[i] > 0 else 0
                    px = start[0] + t * (end[0] - start[0])
                    py = start[1] + t * (end[1] - start[1])
                    
                    dx = end[0] - start[0]
                    dy = end[1] - start[1]
                    length = math.sqrt(dx*dx + dy*dy)
                    if length > 0:
                        nx = outward * dy / length
                        ny = -outward * dx / length
                        
                        points.append(((px, py), (nx, ny)))
                    break
                cumulative += edge_lengths[i]
        
        return points
    
    def ray_intersect(self, origin: Tuple[float, float], direction: Tuple[float, float]) -> Optional[Tuple[float, float, float]]:
        """Find closest intersection with polygon edges."""
        closest = None
        
        ray_length = 2000
        end_point = (origin[0] + direction[0] * ray_length,
                     origin[1] + direction[1] * ray_length)
        
        for edge_start, edge_end in self.get_edges():
            result = line_segment_intersection(origin, end_point, edge_start, edge_end)
            if result:
                if closest is None or result[2] < closest[2]:
                    closest = result
        
        return closest
    
    def get_control_points(self) -> List[Tuple[float, float]]:
        return list(self.vertices)
    
    def set_control_point(self, index: int, pos: Tuple[float, float]) -> None:
        if 0 <= index < len(self.vertices):
            self.vertices[index] = pos
    
    def draw(self, screen: pygame.Surface, color: Tuple[int, int, int], 
             fill_color: Tuple[int, int, int, int], in_progress: bool = False,
             selected_point: int = -1):
        if len(self.vertices) >= 3 and not in_progress:
            s = pygame.Surface((CANVAS_SIZE, CANVAS_SIZE), pygame.SRCALPHA)
            pygame.draw.polygon(s, fill_color, self.vertices)
            screen.blit(s, (0, 0))
        
        if len(self.vertices) >= 2:
            for i in range(len(self.vertices) - 1):
                pygame.draw.line(screen, color, self.vertices[i], self.vertices[i + 1], 2)
            if not in_progress and len(self.vertices) >= 3:
                pygame.draw.line(screen, color, self.vertices[-1], self.vertices[0], 2)
        
        for i, v in enumerate(self.vertices):
            if i == selected_point:
                # Highlighted control point
                pygame.draw.circle(screen, (255, 255, 100), (int(v[0]), int(v[1])), 8)
                pygame.draw.circle(screen, color, (int(v[0]), int(v[1])), 5)
            else:
                pygame.draw.circle(screen, VERTEX_COLOR, (int(v[0]), int(v[1])), 5)
                pygame.draw.circle(screen, color, (int(v[0]), int(v[1])), 3)


@dataclass
class Circle(Shape):
    center: Optional[Tuple[float, float]] = None
    radius: float = 0.0
    
    def is_complete(self) -> bool:
        return self.center is not None and self.radius > 5
    
    def get_perimeter_points(self, num_points: int) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
        """Get points around circle with outward normals."""
        if not self.is_complete():
            return []
        
        points = []
        for _ in range(num_points):
            angle = random.uniform(0, 2 * math.pi)
            nx = math.cos(angle)
            ny = math.sin(angle)
            px = self.center[0] + self.radius * nx
            py = self.center[1] + self.radius * ny
            points.append(((px, py), (nx, ny)))
        
        return points
    
    def ray_intersect(self, origin: Tuple[float, float], direction: Tuple[float, float]) -> Optional[Tuple[float, float, float]]:
        """Find intersection of ray with circle."""
        if not self.is_complete():
            return None
        
        # Ray: P = origin + t * direction
        # Circle: |P - center|^2 = radius^2
        # Solve: |origin + t*dir - center|^2 = r^2
        
        ox, oy = origin
        dx, dy = direction
        cx, cy = self.center
        r = self.radius
        
        # Vector from center to origin
        fx = ox - cx
        fy = oy - cy
        
        a = dx*dx + dy*dy
        b = 2 * (fx*dx + fy*dy)
        c = fx*fx + fy*fy - r*r
        
        discriminant = b*b - 4*a*c
        
        if discriminant < 0:
            return None
        
        sqrt_disc = math.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2*a)
        t2 = (-b + sqrt_disc) / (2*a)
        
        # Return closest positive t
        t = None
        if t1 > 1e-6:
            t = t1
        elif t2 > 1e-6:
            t = t2
        
        if t is None:
            return None
        
        hit_x = ox + t * dx
        hit_y = oy + t * dy
        return (hit_x, hit_y, t)
    
    def get_control_points(self) -> List[Tuple[float, float]]:
        """Control point 0 is center, point 1 is on the edge (for radius)."""
        points = []
        if self.center:
            points.append(self.center)
            # Add a point on the edge for radius adjustment
            if self.radius > 0:
                points.append((self.center[0] + self.radius, self.center[1]))
        return points
    
    def set_control_point(self, index: int, pos: Tuple[float, float]) -> None:
        if index == 0 and self.center:
            # Moving center - keep radius the same
            self.center = pos
        elif index == 1 and self.center:
            # Moving edge point - adjust radius
            dx = pos[0] - self.center[0]
            dy = pos[1] - self.center[1]
            self.radius = max(5, math.sqrt(dx*dx + dy*dy))
    
    def draw(self, screen: pygame.Surface, color: Tuple[int, int, int], 
             fill_color: Tuple[int, int, int, int], in_progress: bool = False,
             selected_point: int = -1):
        if self.center is None:
            return
        
        cx, cy = int(self.center[0]), int(self.center[1])
        r = int(self.radius)
        
        if r > 0:
            # Semi-transparent fill
            s = pygame.Surface((CANVAS_SIZE, CANVAS_SIZE), pygame.SRCALPHA)
            pygame.draw.circle(s, fill_color, (cx, cy), r)
            screen.blit(s, (0, 0))
            
            # Outline
            pygame.draw.circle(screen, color, (cx, cy), r, 2)
            
            # Radius control point (on edge)
            rx, ry = int(self.center[0] + self.radius), int(self.center[1])
            if selected_point == 1:
                pygame.draw.circle(screen, (255, 255, 100), (rx, ry), 8)
                pygame.draw.circle(screen, color, (rx, ry), 5)
            else:
                pygame.draw.circle(screen, VERTEX_COLOR, (rx, ry), 5)
                pygame.draw.circle(screen, color, (rx, ry), 3)
        
        # Center point
        if selected_point == 0:
            pygame.draw.circle(screen, (255, 255, 100), (cx, cy), 8)
            pygame.draw.circle(screen, color, (cx, cy), 5)
        else:
            pygame.draw.circle(screen, VERTEX_COLOR, (cx, cy), 5)
            pygame.draw.circle(screen, color, (cx, cy), 3)


@dataclass
class HalfPlane(Shape):
    """
    Infinite half-plane defined by a line and which side is 'in'.
    point1, point2 define the line.
    inside_point indicates which side of the line has the surface.
    The surface normal points toward the outside (away from inside_point).
    """
    point1: Optional[Tuple[float, float]] = None
    point2: Optional[Tuple[float, float]] = None
    inside_point: Optional[Tuple[float, float]] = None
    
    def is_complete(self) -> bool:
        return (self.point1 is not None and 
                self.point2 is not None and 
                self.inside_point is not None)
    
    def get_line_direction(self) -> Tuple[float, float]:
        """Get normalized direction along the line."""
        if self.point1 is None or self.point2 is None:
            return (1, 0)
        dx = self.point2[0] - self.point1[0]
        dy = self.point2[1] - self.point1[1]
        length = math.sqrt(dx*dx + dy*dy)
        if length < 1e-10:
            return (1, 0)
        return (dx/length, dy/length)
    
    def get_outward_normal(self) -> Tuple[float, float]:
        """Get normal pointing away from inside_point (toward outside/radiation direction)."""
        if not self.is_complete():
            return (0, -1)
        
        line_dir = self.get_line_direction()
        # Perpendicular to line
        nx, ny = -line_dir[1], line_dir[0]
        
        # Check if this points toward or away from inside_point
        # Vector from a point on line to inside_point
        to_inside_x = self.inside_point[0] - self.point1[0]
        to_inside_y = self.inside_point[1] - self.point1[1]
        
        # If normal points toward inside, flip it
        if nx * to_inside_x + ny * to_inside_y > 0:
            nx, ny = -nx, -ny
        
        return (nx, ny)
    
    def get_perimeter_points(self, num_points: int) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
        """Get sample points along the infinite line with outward normals.
        
        For infinite half-planes, we sample uniformly along a very large extent
        of the line, since rays from distant points can still reach finite objects.
        """
        if not self.is_complete():
            return []
        
        line_dir = self.get_line_direction()
        normal = self.get_outward_normal()
        
        points = []
        
        # Sample along a very large extent of the line
        # This ensures we capture view factors even for rays that would
        # intersect objects from far away on the infinite plane
        sample_extent = 5000  # Large enough to cover rays from far away
        
        for _ in range(num_points):
            # Random parameter along line (extended far beyond canvas)
            t = random.uniform(-sample_extent, sample_extent)
            px = self.point1[0] + t * line_dir[0]
            py = self.point1[1] + t * line_dir[1]
            points.append(((px, py), normal))
        
        return points
    
    def ray_intersect(self, origin: Tuple[float, float], direction: Tuple[float, float]) -> Optional[Tuple[float, float, float]]:
        """Find intersection of ray with infinite line (half-plane boundary)."""
        if self.point1 is None or self.point2 is None:
            return None
        
        # Line defined by point1 and point2 (extended infinitely)
        x1, y1 = self.point1
        x2, y2 = self.point2
        
        # Ray: origin + t * direction
        ox, oy = origin
        dx, dy = direction
        
        # Line direction
        lx = x2 - x1
        ly = y2 - y1
        
        denom = dx * ly - dy * lx
        
        if abs(denom) < 1e-10:
            return None  # Parallel
        
        t = ((x1 - ox) * ly - (y1 - oy) * lx) / denom
        
        if t > 1e-6:
            hit_x = ox + t * dx
            hit_y = oy + t * dy
            return (hit_x, hit_y, t)
        
        return None
    
    def point_is_inside(self, point: Tuple[float, float]) -> bool:
        """Check if a point is on the 'inside' of the half-plane."""
        if not self.is_complete():
            return False
        
        normal = self.get_outward_normal()
        to_point_x = point[0] - self.point1[0]
        to_point_y = point[1] - self.point1[1]
        
        # Point is inside if it's on the opposite side of the normal
        return normal[0] * to_point_x + normal[1] * to_point_y < 0
    
    def get_control_points(self) -> List[Tuple[float, float]]:
        """Control points: 0=point1, 1=point2, 2=inside_point."""
        points = []
        if self.point1:
            points.append(self.point1)
        if self.point2:
            points.append(self.point2)
        if self.inside_point:
            points.append(self.inside_point)
        return points
    
    def set_control_point(self, index: int, pos: Tuple[float, float]) -> None:
        if index == 0:
            self.point1 = pos
        elif index == 1:
            self.point2 = pos
        elif index == 2:
            self.inside_point = pos
    
    def draw(self, screen: pygame.Surface, color: Tuple[int, int, int], 
             fill_color: Tuple[int, int, int, int], in_progress: bool = False,
             selected_point: int = -1):
        if self.point1 is None:
            return
        
        # Draw the line extended to canvas edges
        if self.point2 is not None:
            line_dir = self.get_line_direction()
            
            # Extend line far beyond canvas
            ext1 = (self.point1[0] - line_dir[0] * 1000,
                    self.point1[1] - line_dir[1] * 1000)
            ext2 = (self.point1[0] + line_dir[0] * 1000,
                    self.point1[1] + line_dir[1] * 1000)
            
            # Draw the "inside" fill area if complete
            if self.is_complete():
                s = pygame.Surface((CANVAS_SIZE, CANVAS_SIZE), pygame.SRCALPHA)
                
                # Create polygon covering the inside half
                normal = self.get_outward_normal()
                # Push line endpoints in the inside direction (opposite of normal)
                offset = 600
                inside_dir = (-normal[0], -normal[1])
                
                poly_points = [
                    ext1,
                    ext2,
                    (ext2[0] + inside_dir[0] * offset, ext2[1] + inside_dir[1] * offset),
                    (ext1[0] + inside_dir[0] * offset, ext1[1] + inside_dir[1] * offset),
                ]
                pygame.draw.polygon(s, fill_color, poly_points)
                screen.blit(s, (0, 0))
                
                # Draw arrow showing normal direction
                mid_x = (self.point1[0] + self.point2[0]) / 2
                mid_y = (self.point1[1] + self.point2[1]) / 2
                arrow_end = (mid_x + normal[0] * 30, mid_y + normal[1] * 30)
                pygame.draw.line(screen, color, (mid_x, mid_y), arrow_end, 2)
                # Arrowhead
                angle = math.atan2(normal[1], normal[0])
                a1 = (arrow_end[0] - 8*math.cos(angle - 0.5),
                      arrow_end[1] - 8*math.sin(angle - 0.5))
                a2 = (arrow_end[0] - 8*math.cos(angle + 0.5),
                      arrow_end[1] - 8*math.sin(angle + 0.5))
                pygame.draw.line(screen, color, arrow_end, a1, 2)
                pygame.draw.line(screen, color, arrow_end, a2, 2)
            
            # Draw the line
            pygame.draw.line(screen, color, ext1, ext2, 3)
        
        # Draw defined points with selection highlighting
        def draw_point(pt: Tuple[float, float], idx: int):
            x, y = int(pt[0]), int(pt[1])
            if idx == selected_point:
                pygame.draw.circle(screen, (255, 255, 100), (x, y), 8)
                pygame.draw.circle(screen, color, (x, y), 5)
            else:
                pygame.draw.circle(screen, VERTEX_COLOR, (x, y), 5)
                pygame.draw.circle(screen, color, (x, y), 3)
        
        if self.point1:
            draw_point(self.point1, 0)
        if self.point2:
            draw_point(self.point2, 1)
        if self.inside_point and self.is_complete():
            # Draw X marker for inside point
            x, y = int(self.inside_point[0]), int(self.inside_point[1])
            if selected_point == 2:
                pygame.draw.circle(screen, (255, 255, 100), (x, y), 8)
            pygame.draw.line(screen, color, (x-5, y-5), (x+5, y+5), 2)
            pygame.draw.line(screen, color, (x-5, y+5), (x+5, y-5), 2)


def line_segment_intersection(p1: Tuple[float, float], p2: Tuple[float, float],
                               p3: Tuple[float, float], p4: Tuple[float, float]) -> Optional[Tuple[float, float, float]]:
    """
    Find intersection of ray from p1 toward p2 with line segment p3-p4.
    Returns (x, y, t) where t is distance along ray, or None if no intersection.
    """
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    
    dx_ray = x2 - x1
    dy_ray = y2 - y1
    dx_seg = x4 - x3
    dy_seg = y4 - y3
    
    denom = dx_ray * dy_seg - dy_ray * dx_seg
    
    if abs(denom) < 1e-10:
        return None
    
    t = ((x3 - x1) * dy_seg - (y3 - y1) * dx_seg) / denom
    u = ((x3 - x1) * dy_ray - (y3 - y1) * dx_ray) / denom
    
    if t > 1e-6 and 0 <= u <= 1:
        return (x1 + t * dx_ray, y1 + t * dy_ray, t)
    
    return None


def random_diffuse_angle() -> float:
    """
    Random ray angle from the surface normal for a diffuse (Lambertian) emitter.
    Intensity falls off with the cosine of the angle, so in 2D it is sin(angle)
    that is uniform, not the angle itself.
    """
    return math.asin(random.uniform(-1.0, 1.0))


def cast_ray(origin: Tuple[float, float], direction: Tuple[float, float],
             source_shape: Shape, target_shape: Shape) -> Tuple[str, Optional[Tuple[float, float]]]:
    """
    Cast a ray and determine what it hits.
    Returns: ('space', None), ('self', hit_point), or ('target', hit_point)
    """
    closest_hit = None
    closest_dist = float('inf')
    hit_type = 'space'
    
    # Check intersection with source shape (self-intersection)
    result = source_shape.ray_intersect(origin, direction)
    if result:
        x, y, t = result
        if t < closest_dist:
            closest_dist = t
            closest_hit = (x, y)
            hit_type = 'self'
    
    # Check intersection with target shape
    result = target_shape.ray_intersect(origin, direction)
    if result:
        x, y, t = result
        if t < closest_dist:
            closest_dist = t
            closest_hit = (x, y)
            hit_type = 'target'
    
    return (hit_type, closest_hit)


def compute_view_factor_single(shape1: Shape, shape2: Shape, 
                               num_points: int, num_rays: int,
                               collect_rays: bool = False) -> Tuple[float, float, List]:
    """
    Single Monte Carlo run for view factor calculation.
    Returns (F12, F21, ray_data for visualization)
    """
    if not shape1.is_complete() or not shape2.is_complete():
        return 0.0, 0.0, []
    
    ray_data = []
    hits_1_to_2 = 0
    total_rays_1 = 0
    
    points_1 = shape1.get_perimeter_points(num_points)
    
    for (px, py), (nx, ny) in points_1:
        for _ in range(num_rays):
            angle = random_diffuse_angle()
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            dx = nx * cos_a - ny * sin_a
            dy = nx * sin_a + ny * cos_a
            
            hit_type, hit_point = cast_ray((px, py), (dx, dy), shape1, shape2)
            
            total_rays_1 += 1
            if hit_type == 'target':
                hits_1_to_2 += 1
                if collect_rays:
                    ray_data.append(('hit', (px, py), hit_point))
            elif hit_type == 'self':
                if collect_rays:
                    ray_data.append(('self', (px, py), hit_point))
            else:
                if collect_rays:
                    end_x = px + dx * 800
                    end_y = py + dy * 800
                    ray_data.append(('space', (px, py), (end_x, end_y)))
    
    F12 = hits_1_to_2 / total_rays_1 if total_rays_1 > 0 else 0.0
    
    # Compute F21
    hits_2_to_1 = 0
    total_rays_2 = 0
    
    points_2 = shape2.get_perimeter_points(num_points)
    
    for (px, py), (nx, ny) in points_2:
        for _ in range(num_rays):
            angle = random_diffuse_angle()
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            dx = nx * cos_a - ny * sin_a
            dy = nx * sin_a + ny * cos_a
            
            hit_type, hit_point = cast_ray((px, py), (dx, dy), shape2, shape1)
            
            total_rays_2 += 1
            if hit_type == 'target':
                hits_2_to_1 += 1
    
    F21 = hits_2_to_1 / total_rays_2 if total_rays_2 > 0 else 0.0
    
    return F12, F21, ray_data


def compute_view_factor(shape1: Shape, shape2: Shape, 
                        num_points: int, num_rays: int,
                        num_runs: int = 1) -> Tuple[float, float, float, float, List]:
    """
    Compute view factor between two shapes using Monte Carlo ray tracing.
    Runs multiple iterations and averages results.
    Returns (F12_mean, F21_mean, F12_std, F21_std, ray_data for visualization)
    """
    if not shape1.is_complete() or not shape2.is_complete():
        return 0.0, 0.0, 0.0, 0.0, []
    
    f12_results = []
    f21_results = []
    ray_data = []
    
    for i in range(num_runs):
        # Only collect rays on the last run (for visualization)
        collect_rays = (i == num_runs - 1)
        f12, f21, rays = compute_view_factor_single(
            shape1, shape2, num_points, num_rays, collect_rays
        )
        f12_results.append(f12)
        f21_results.append(f21)
        if collect_rays:
            ray_data = rays
    
    # Calculate mean
    f12_mean = sum(f12_results) / len(f12_results)
    f21_mean = sum(f21_results) / len(f21_results)
    
    # Calculate standard deviation
    if num_runs > 1:
        f12_var = sum((x - f12_mean)**2 for x in f12_results) / (num_runs - 1)
        f21_var = sum((x - f21_mean)**2 for x in f21_results) / (num_runs - 1)
        f12_std = math.sqrt(f12_var)
        f21_std = math.sqrt(f21_var)
    else:
        f12_std = 0.0
        f21_std = 0.0
    
    return f12_mean, f21_mean, f12_std, f21_std, ray_data


class Slider:
    def __init__(self, x: int, y: int, width: int, min_val: int, max_val: int, 
                 initial: int, label: str):
        self.rect = pygame.Rect(x, y, width, 24)
        self.min_val = min_val
        self.max_val = max_val
        self.value = initial
        self.label = label
        self.dragging = False
        self.knob_radius = 10
    
    def get_knob_x(self) -> int:
        ratio = (self.value - self.min_val) / (self.max_val - self.min_val)
        return int(self.rect.x + 10 + ratio * (self.rect.width - 20))
    
    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN:
            knob_x = self.get_knob_x()
            knob_rect = pygame.Rect(knob_x - self.knob_radius, 
                                    self.rect.y + self.rect.height//2 - self.knob_radius,
                                    self.knob_radius * 2, self.knob_radius * 2)
            if knob_rect.collidepoint(event.pos) or self.rect.collidepoint(event.pos):
                self.dragging = True
                self._update_value(event.pos[0])
                return True
        elif event.type == pygame.MOUSEBUTTONUP:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self._update_value(event.pos[0])
            return True
        return False
    
    def _update_value(self, mouse_x: int):
        ratio = (mouse_x - self.rect.x - 10) / (self.rect.width - 20)
        ratio = max(0, min(1, ratio))
        self.value = int(self.min_val + ratio * (self.max_val - self.min_val))
    
    def draw(self, screen: pygame.Surface):
        label_surf = FONT_SMALL.render(f"{self.label}: {self.value}", True, TEXT_COLOR)
        screen.blit(label_surf, (self.rect.x, self.rect.y - 18))
        
        track_rect = pygame.Rect(self.rect.x + 10, self.rect.y + self.rect.height//2 - 3,
                                 self.rect.width - 20, 6)
        pygame.draw.rect(screen, SLIDER_BG, track_rect, border_radius=3)
        
        knob_x = self.get_knob_x()
        fill_rect = pygame.Rect(self.rect.x + 10, self.rect.y + self.rect.height//2 - 3,
                                knob_x - self.rect.x - 10, 6)
        pygame.draw.rect(screen, SLIDER_FILL, fill_rect, border_radius=3)
        
        pygame.draw.circle(screen, SLIDER_FILL, 
                          (knob_x, self.rect.y + self.rect.height//2), self.knob_radius)
        pygame.draw.circle(screen, (255, 255, 255), 
                          (knob_x, self.rect.y + self.rect.height//2), self.knob_radius - 3)


class Button:
    def __init__(self, x: int, y: int, width: int, height: int, text: str):
        self.rect = pygame.Rect(x, y, width, height)
        self.text = text
        self.hovered = False
        self.active = False
        self.selected = False
    
    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEMOTION:
            self.hovered = self.rect.collidepoint(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if self.rect.collidepoint(event.pos):
                return True
        return False
    
    def draw(self, screen: pygame.Surface):
        if self.selected:
            color = BUTTON_SELECTED
        elif self.active:
            color = BUTTON_ACTIVE
        elif self.hovered:
            color = BUTTON_HOVER
        else:
            color = BUTTON_COLOR
        
        pygame.draw.rect(screen, color, self.rect, border_radius=6)
        pygame.draw.rect(screen, (80, 80, 100), self.rect, 1, border_radius=6)
        
        text_surf = FONT_MAIN.render(self.text, True, TEXT_COLOR)
        text_rect = text_surf.get_rect(center=self.rect.center)
        screen.blit(text_surf, text_rect)


class ViewFactorApp:
    def __init__(self):
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Radiation View Factor Calculator")
        
        self.clock = pygame.time.Clock()
        self.running = True
        
        # Shape type selection
        self.shape_types = ['polygon', 'circle', 'halfplane']
        self.current_shape_type = 'polygon'
        
        # State
        self.state = 'drawing_shape1'  # drawing_shape1, drawing_shape2, computing
        self.current_shape: Optional[Shape] = None
        self.temp_radius = 0  # For circle drawing
        
        self.shape1: Optional[Shape] = None
        self.shape2: Optional[Shape] = None
        
        # Editing state for dragging control points
        self.dragging_shape: Optional[int] = None  # 1 or 2
        self.dragging_point_index: int = -1
        self.hovered_shape: Optional[int] = None
        self.hovered_point_index: int = -1
        
        # Results
        self.F12 = 0.0
        self.F21 = 0.0
        self.F12_std = 0.0
        self.F21_std = 0.0
        self.compute_time: float = 0.0
        self.ray_data: List = []
        self.show_rays = True
        
        # UI Elements
        panel_x = CANVAS_SIZE + 20
        
        # Shape type buttons
        self.polygon_btn = Button(panel_x, 85, 75, 28, "Polygon")
        self.circle_btn = Button(panel_x + 80, 85, 75, 28, "Circle")
        self.halfplane_btn = Button(panel_x + 160, 85, 95, 28, "Half-Plane")
        self.polygon_btn.selected = True
        
        self.done_button = Button(panel_x, 210, 120, 36, "Done")
        self.reset_button = Button(panel_x + 130, 210, 120, 36, "Reset")
        self.compute_button = Button(panel_x, 480, 240, 40, "Compute View Factor")
        self.toggle_rays_button = Button(panel_x, 530, 240, 36, "Toggle Rays")
        
        self.points_slider = Slider(panel_x, 320, 240, 10, 200, 50, "Test Points")
        self.rays_slider = Slider(panel_x, 375, 240, 5, 100, 20, "Rays per Point")
        self.runs_slider = Slider(panel_x, 430, 240, 1, 50, 5, "MC Runs (averaged)")
        
        # Initialize current shape
        self._init_new_shape()
    
    def _init_new_shape(self):
        """Initialize a new shape based on current type."""
        if self.current_shape_type == 'polygon':
            self.current_shape = Polygon()
        elif self.current_shape_type == 'circle':
            self.current_shape = Circle()
        elif self.current_shape_type == 'halfplane':
            self.current_shape = HalfPlane()
    
    def _get_current_color(self) -> Tuple[Tuple[int, int, int], Tuple[int, int, int, int]]:
        """Get color based on which shape we're drawing."""
        if self.state == 'drawing_shape1':
            return (SHAPE1_COLOR, SHAPE1_FILL)
        else:
            return (SHAPE2_COLOR, SHAPE2_FILL)
    
    def handle_events(self):
        mouse_pos = pygame.mouse.get_pos()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return
            
            # Handle sliders (but not while dragging a shape point)
            if self.dragging_shape is None:
                self.points_slider.handle_event(event)
                self.rays_slider.handle_event(event)
                self.runs_slider.handle_event(event)
            
            # Handle shape type buttons (only when not in computing state)
            if self.state != 'computing':
                if self.polygon_btn.handle_event(event):
                    self.current_shape_type = 'polygon'
                    self.polygon_btn.selected = True
                    self.circle_btn.selected = False
                    self.halfplane_btn.selected = False
                    self._init_new_shape()
                
                if self.circle_btn.handle_event(event):
                    self.current_shape_type = 'circle'
                    self.polygon_btn.selected = False
                    self.circle_btn.selected = True
                    self.halfplane_btn.selected = False
                    self._init_new_shape()
                
                if self.halfplane_btn.handle_event(event):
                    self.current_shape_type = 'halfplane'
                    self.polygon_btn.selected = False
                    self.circle_btn.selected = False
                    self.halfplane_btn.selected = True
                    self._init_new_shape()
            
            # Handle other buttons
            if self.done_button.handle_event(event):
                self.finish_shape()
            
            if self.reset_button.handle_event(event):
                self.reset()
            
            if self.compute_button.handle_event(event):
                self.compute()
            
            if self.toggle_rays_button.handle_event(event):
                self.show_rays = not self.show_rays
            
            # Handle canvas clicks
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if event.pos[0] < CANVAS_SIZE:
                    # First check if clicking on a control point of completed shapes
                    clicked_on_control = False
                    
                    if self.shape1:
                        pt_idx = self.shape1.find_control_point_at(event.pos)
                        if pt_idx >= 0:
                            self.dragging_shape = 1
                            self.dragging_point_index = pt_idx
                            clicked_on_control = True
                    
                    if not clicked_on_control and self.shape2:
                        pt_idx = self.shape2.find_control_point_at(event.pos)
                        if pt_idx >= 0:
                            self.dragging_shape = 2
                            self.dragging_point_index = pt_idx
                            clicked_on_control = True
                    
                    # If not clicking on control point, handle normal drawing
                    if not clicked_on_control:
                        if self.state in ['drawing_shape1', 'drawing_shape2']:
                            self._handle_canvas_click(event.pos)
            
            # Handle mouse button release
            if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                if self.dragging_shape is not None:
                    self.dragging_shape = None
                    self.dragging_point_index = -1
                    # Clear cached ray data since shape changed
                    self.ray_data = []
            
            # Handle mouse motion
            if event.type == pygame.MOUSEMOTION:
                # Dragging a control point
                if self.dragging_shape is not None:
                    shape = self.shape1 if self.dragging_shape == 1 else self.shape2
                    if shape:
                        shape.set_control_point(self.dragging_point_index, mouse_pos)
                        # Clear results since shape changed
                        self.F12 = 0.0
                        self.F21 = 0.0
                        self.F12_std = 0.0
                        self.F21_std = 0.0
                        self.compute_time = 0.0
                else:
                    # Update hover state for control points
                    self.hovered_shape = None
                    self.hovered_point_index = -1
                    
                    if mouse_pos[0] < CANVAS_SIZE:
                        if self.shape1:
                            pt_idx = self.shape1.find_control_point_at(mouse_pos)
                            if pt_idx >= 0:
                                self.hovered_shape = 1
                                self.hovered_point_index = pt_idx
                        
                        if self.hovered_shape is None and self.shape2:
                            pt_idx = self.shape2.find_control_point_at(mouse_pos)
                            if pt_idx >= 0:
                                self.hovered_shape = 2
                                self.hovered_point_index = pt_idx
                    
                    # Handle circle radius preview during drawing
                    if self.current_shape_type == 'circle' and isinstance(self.current_shape, Circle):
                        if self.current_shape.center is not None and not self.current_shape.is_complete():
                            dx = mouse_pos[0] - self.current_shape.center[0]
                            dy = mouse_pos[1] - self.current_shape.center[1]
                            self.current_shape.radius = math.sqrt(dx*dx + dy*dy)
    
    def _handle_canvas_click(self, pos: Tuple[int, int]):
        """Handle a click on the canvas based on current shape type."""
        if self.current_shape_type == 'polygon':
            if isinstance(self.current_shape, Polygon):
                self.current_shape.vertices.append(pos)
        
        elif self.current_shape_type == 'circle':
            if isinstance(self.current_shape, Circle):
                if self.current_shape.center is None:
                    self.current_shape.center = pos
                else:
                    # Set final radius
                    dx = pos[0] - self.current_shape.center[0]
                    dy = pos[1] - self.current_shape.center[1]
                    self.current_shape.radius = math.sqrt(dx*dx + dy*dy)
        
        elif self.current_shape_type == 'halfplane':
            if isinstance(self.current_shape, HalfPlane):
                if self.current_shape.point1 is None:
                    self.current_shape.point1 = pos
                elif self.current_shape.point2 is None:
                    self.current_shape.point2 = pos
                elif self.current_shape.inside_point is None:
                    self.current_shape.inside_point = pos
    
    def finish_shape(self):
        """Finish current shape and move to next state."""
        if self.current_shape and self.current_shape.is_complete():
            if self.state == 'drawing_shape1':
                self.shape1 = self.current_shape
                self.state = 'drawing_shape2'
                self._init_new_shape()
            elif self.state == 'drawing_shape2':
                self.shape2 = self.current_shape
                self.state = 'computing'
                self.current_shape = None
    
    def reset(self):
        self.state = 'drawing_shape1'
        self.shape1 = None
        self.shape2 = None
        self.F12 = 0.0
        self.F21 = 0.0
        self.F12_std = 0.0
        self.F21_std = 0.0
        self.compute_time = 0.0
        self.ray_data = []
        self.dragging_shape = None
        self.dragging_point_index = -1
        self.hovered_shape = None
        self.hovered_point_index = -1
        self._init_new_shape()
    
    def compute(self):
        if self.shape1 and self.shape2:
            start_time = time.perf_counter()
            self.F12, self.F21, self.F12_std, self.F21_std, self.ray_data = compute_view_factor(
                self.shape1, self.shape2,
                self.points_slider.value,
                self.rays_slider.value,
                self.runs_slider.value
            )
            self.compute_time = time.perf_counter() - start_time
    
    def draw_grid(self):
        """Draw subtle grid on canvas."""
        for x in range(0, CANVAS_SIZE, 50):
            pygame.draw.line(self.screen, GRID_COLOR, (x, 0), (x, SCREEN_HEIGHT))
        for y in range(0, SCREEN_HEIGHT, 50):
            pygame.draw.line(self.screen, GRID_COLOR, (0, y), (CANVAS_SIZE, y))
    
    def draw_rays(self):
        """Draw ray visualization."""
        if not self.show_rays or not self.ray_data:
            return
        
        s = pygame.Surface((CANVAS_SIZE, SCREEN_HEIGHT), pygame.SRCALPHA)
        
        for ray_type, start, end in self.ray_data:
            if ray_type == 'hit':
                color = RAY_HIT
            elif ray_type == 'self':
                color = RAY_INTERNAL
            else:
                color = RAY_SPACE
            
            # The surface clips the line at the canvas edge. Clamping the end
            # point instead would bend rays that leave the canvas.
            pygame.draw.line(s, color, start, end, 1)
        
        self.screen.blit(s, (0, 0))
    
    def _get_shape_info(self, shape: Optional[Shape]) -> str:
        """Get info string for a shape."""
        if shape is None:
            return "None"
        if isinstance(shape, Polygon):
            return f"Polygon ({len(shape.vertices)} vtx)"
        elif isinstance(shape, Circle):
            return f"Circle (r={int(shape.radius)})"
        elif isinstance(shape, HalfPlane):
            return "Half-Plane"
        return "Shape"
    
    def draw_panel(self):
        """Draw the control panel."""
        panel_x = CANVAS_SIZE
        
        # Panel background
        pygame.draw.rect(self.screen, (25, 25, 35), 
                        (panel_x, 0, PANEL_WIDTH, SCREEN_HEIGHT))
        pygame.draw.line(self.screen, (50, 50, 65), 
                        (panel_x, 0), (panel_x, SCREEN_HEIGHT), 2)
        
        # Title
        title = FONT_TITLE.render("View Factor Calculator", True, SLIDER_FILL)
        self.screen.blit(title, (panel_x + 20, 20))
        
        # State indicator
        state_texts = {
            'drawing_shape1': ("Draw Shape 1", SHAPE1_COLOR),
            'drawing_shape2': ("Draw Shape 2", SHAPE2_COLOR),
            'computing': ("Ready to Compute", (100, 200, 100))
        }
        state_text, state_color = state_texts[self.state]
        
        pygame.draw.circle(self.screen, state_color, (panel_x + 30, 55), 6)
        state_surf = FONT_MAIN.render(state_text, True, TEXT_COLOR)
        self.screen.blit(state_surf, (panel_x + 45, 47))
        
        # Shape type selector
        type_label = FONT_SMALL.render("Shape Type:", True, (140, 140, 160))
        self.screen.blit(type_label, (panel_x + 20, 70))
        
        self.polygon_btn.draw(self.screen)
        self.circle_btn.draw(self.screen)
        self.halfplane_btn.draw(self.screen)
        
        # Instructions based on shape type
        y = 120
        if self.current_shape_type == 'polygon':
            instructions = [
                "Click to add vertices",
                "Need at least 3 points",
                "Click 'Done' to finish"
            ]
        elif self.current_shape_type == 'circle':
            instructions = [
                "Click to set center",
                "Move mouse to set radius",
                "Click again to confirm"
            ]
        else:  # halfplane
            instructions = [
                "Click 2 points for line",
                "Click 3rd point to set",
                "which side is 'inside'"
            ]
        
        for inst in instructions:
            inst_surf = FONT_SMALL.render(inst, True, (140, 140, 160))
            self.screen.blit(inst_surf, (panel_x + 20, y))
            y += 18
        
        # Shape status
        y = 178
        s1_info = self._get_shape_info(self.shape1)
        s2_info = self._get_shape_info(self.shape2)
        
        pygame.draw.circle(self.screen, SHAPE1_COLOR, (panel_x + 30, y + 6), 4)
        s1_surf = FONT_SMALL.render(f"Shape 1: {s1_info}", True, TEXT_COLOR)
        self.screen.blit(s1_surf, (panel_x + 45, y))
        
        y += 18
        pygame.draw.circle(self.screen, SHAPE2_COLOR, (panel_x + 30, y + 6), 4)
        s2_surf = FONT_SMALL.render(f"Shape 2: {s2_info}", True, TEXT_COLOR)
        self.screen.blit(s2_surf, (panel_x + 45, y))
        
        # Buttons
        can_finish = self.current_shape is not None and self.current_shape.is_complete()
        self.done_button.active = can_finish and self.state != 'computing'
        self.done_button.draw(self.screen)
        self.reset_button.draw(self.screen)
        
        # Divider
        pygame.draw.line(self.screen, (50, 50, 65),
                        (panel_x + 20, 260), (panel_x + PANEL_WIDTH - 20, 260))
        
        # Parameters section
        params_title = FONT_MAIN.render("Monte Carlo Parameters", True, SLIDER_FILL)
        self.screen.blit(params_title, (panel_x + 20, 275))
        
        self.points_slider.draw(self.screen)
        self.rays_slider.draw(self.screen)
        self.runs_slider.draw(self.screen)
        
        # Compute button
        self.compute_button.active = self.shape1 is not None and self.shape2 is not None
        self.compute_button.draw(self.screen)
        
        self.toggle_rays_button.draw(self.screen)
        
        # Results
        pygame.draw.line(self.screen, (50, 50, 65),
                        (panel_x + 20, 575), (panel_x + PANEL_WIDTH - 20, 575))
        
        results_title = FONT_MAIN.render("Results", True, SLIDER_FILL)
        self.screen.blit(results_title, (panel_x + 20, 580))
        
        # F12 result with std deviation
        pygame.draw.circle(self.screen, SHAPE1_COLOR, (panel_x + 30, 608), 4)
        pygame.draw.circle(self.screen, SHAPE2_COLOR, (panel_x + 40, 608), 4)
        f12_text = f"F₁₂ = {self.F12:.4f}"
        if self.runs_slider.value > 1 and self.F12_std > 0:
            f12_text += f" ± {self.F12_std:.4f}"
        f12_surf = FONT_SMALL.render(f12_text, True, TEXT_COLOR)
        self.screen.blit(f12_surf, (panel_x + 55, 600))
        
        # F21 result with std deviation
        pygame.draw.circle(self.screen, SHAPE2_COLOR, (panel_x + 30, 628), 4)
        pygame.draw.circle(self.screen, SHAPE1_COLOR, (panel_x + 40, 628), 4)
        f21_text = f"F₂₁ = {self.F21:.4f}"
        if self.runs_slider.value > 1 and self.F21_std > 0:
            f21_text += f" ± {self.F21_std:.4f}"
        f21_surf = FONT_SMALL.render(f21_text, True, TEXT_COLOR)
        self.screen.blit(f21_surf, (panel_x + 55, 620))
        
        # Total rays info and compute time
        total_rays = self.points_slider.value * self.rays_slider.value * self.runs_slider.value * 2
        rays_text = f"Total rays: {total_rays:,}"
        rays_surf = FONT_SMALL.render(rays_text, True, (100, 100, 120))
        self.screen.blit(rays_surf, (panel_x + 20, 645))
        
        # Computation time
        if self.compute_time > 0:
            if self.compute_time < 1.0:
                time_text = f"Compute time: {self.compute_time*1000:.1f} ms"
            else:
                time_text = f"Compute time: {self.compute_time:.2f} s"
            time_surf = FONT_SMALL.render(time_text, True, (100, 100, 120))
            self.screen.blit(time_surf, (panel_x + 20, 660))
    
    def draw(self):
        self.screen.fill(BG_COLOR)
        
        # Draw canvas area
        self.draw_grid()
        
        # Draw rays (behind shapes)
        self.draw_rays()
        
        # Draw completed shapes with selection highlighting
        if self.shape1:
            selected_pt = -1
            if self.dragging_shape == 1:
                selected_pt = self.dragging_point_index
            elif self.hovered_shape == 1:
                selected_pt = self.hovered_point_index
            self.shape1.draw(self.screen, SHAPE1_COLOR, SHAPE1_FILL, 
                           selected_point=selected_pt)
        
        if self.shape2:
            selected_pt = -1
            if self.dragging_shape == 2:
                selected_pt = self.dragging_point_index
            elif self.hovered_shape == 2:
                selected_pt = self.hovered_point_index
            self.shape2.draw(self.screen, SHAPE2_COLOR, SHAPE2_FILL,
                           selected_point=selected_pt)
        
        # Draw current in-progress shape
        if self.current_shape and self.state != 'computing':
            color, fill = self._get_current_color()
            self.current_shape.draw(self.screen, color, fill, in_progress=True,
                                   selected_point=-1)
            
            # For polygon, draw line to mouse cursor
            if isinstance(self.current_shape, Polygon) and self.current_shape.vertices:
                mouse_pos = pygame.mouse.get_pos()
                if mouse_pos[0] < CANVAS_SIZE:
                    pygame.draw.line(self.screen, color,
                                   self.current_shape.vertices[-1], mouse_pos, 1)
        
        # Draw panel
        self.draw_panel()
        
        pygame.display.flip()
    
    def run(self):
        while self.running:
            self.handle_events()
            self.draw()
            self.clock.tick(60)
        
        pygame.quit()


if __name__ == "__main__":
    app = ViewFactorApp()
    app.run()
