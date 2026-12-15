// Draw the three racing stripes from the Studio header at each macOS icon size.
import AppKit

let folder = URL(fileURLWithPath: CommandLine.arguments[1])
try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
let accent = NSColor(srgbRed: 141/255, green: 185/255, blue: 255/255, alpha: 1)
let shapes: [[(CGFloat, CGFloat)]] = [
    [(45,385),(156,127),(227,127),(116,385)], [(159,385),(270,127),(341,127),(230,385)],
    [(273,385),(345,215),(416,215),(344,385)], [(356,189),(383,127),(454,127),(427,189)],
]

func draw(_ pixels: Int) -> Data {
    let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels, bitsPerSample: 8,
                                  samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                  colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)
    // macOS icons keep a margin: an 824 px tile inside a 1024 px canvas.
    let transform = NSAffineTransform()
    transform.scale(by: CGFloat(pixels) / 1024)
    transform.translateX(by: 100, yBy: 924)
    transform.scaleX(by: 824 / 512, yBy: -824 / 512)
    transform.concat()
    let tile = NSBezierPath(roundedRect: NSRect(x: 2, y: 2, width: 508, height: 508), xRadius: 114, yRadius: 114)
    NSColor(srgbRed: 23/255, green: 30/255, blue: 40/255, alpha: 1).setFill()
    tile.fill()
    NSColor(srgbRed: 48/255, green: 60/255, blue: 76/255, alpha: 1).setStroke()
    tile.lineWidth = 4
    tile.stroke()
    accent.setFill()
    for shape in shapes {
        let path = NSBezierPath()
        path.move(to: NSPoint(x: shape[0].0, y: shape[0].1))
        for p in shape.dropFirst() { path.line(to: NSPoint(x: p.0, y: p.1)) }
        path.close()
        path.fill()
    }
    NSGraphicsContext.current?.flushGraphics()
    return bitmap.representation(using: .png, properties: [:])!
}

for size in [16, 32, 128, 256, 512] {
    try draw(size).write(to: folder.appendingPathComponent("icon_\(size)x\(size).png"))
    try draw(size * 2).write(to: folder.appendingPathComponent("icon_\(size)x\(size)@2x.png"))
}
