struct Point {
    x: i32,
    y: i32,
}

impl Point {
    fn new(x: i32, y: i32) -> Point {
        Point { x, y }
    }

    fn manhattan(&self) -> i32 {
        let ax = if self.x < 0 { -self.x } else { self.x };
        let ay = if self.y < 0 { -self.y } else { self.y };
        ax + ay
    }
}

enum Shape {
    Circle(i32),
    Rect(i32, i32),
}

fn area_approx(s: Shape) -> i32 {
    match s {
        Shape::Circle(r) => 3 * r * r,
        Shape::Rect(w, h) => w * h,
    }
}

fn main() {
    let p = Point::new(3, -4);
    println!("Manhattan distance: {}", p.manhattan());
    let c = Shape::Circle(5);
    let r = Shape::Rect(4, 6);
    println!("Circle approx: {}, Rect: {}", area_approx(c), area_approx(r));
}
