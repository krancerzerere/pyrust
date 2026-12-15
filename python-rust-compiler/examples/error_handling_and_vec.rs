fn divide(a: i32, b: i32) -> Result<i32, i32> {
    if b == 0 {
        Err(-1)
    } else {
        Ok(a / b)
    }
}

fn compute(a: i32, b: i32) -> Result<i32, i32> {
    let q = divide(a, b)?;
    Ok(q + 10)
}

fn main() {
    let mut v = Vec::new();
    v.push(10);
    v.push(20);
    v.push(30);
    println!("Vec len = {}", v.len());

    match compute(40, 4) {
        Ok(val) => println!("compute(40, 4) = {}", val),
        Err(e) => println!("error = {}", e),
    }

    match compute(40, 0) {
        Ok(val) => println!("unexpected = {}", val),
        Err(e) => println!("caught divide by zero = {}", e),
    }
}
