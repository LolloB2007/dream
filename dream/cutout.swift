// Cuts the main object out of a picture with macOS's own Vision framework.
//
//   /usr/bin/swift cutout.swift <picture> <cutout.png>
//
// Writes a PNG with a transparent background at the size of the picture. A
// picture that already has transparency is only converted. Exit code 3: no
// object was found.
import CoreImage
import Foundation
import Vision

func fail(_ message: String, _ code: Int32 = 1) -> Never {
    FileHandle.standardError.write((message + "\n").data(using: .utf8)!)
    exit(code)
}

let args = CommandLine.arguments
guard args.count == 3 else { fail("usage: cutout.swift <picture> <cutout.png>", 2) }
guard let picture = CIImage(
    contentsOf: URL(fileURLWithPath: args[1]), options: [.applyOrientationProperty: true]
) else { fail("the picture could not be read") }

let context = CIContext()

/// True when some pixel of the picture is see-through.
func hasTransparency(_ image: CIImage) -> Bool {
    guard let low = CIFilter(
        name: "CIAreaMinimumAlpha",
        parameters: [kCIInputImageKey: image, kCIInputExtentKey: CIVector(cgRect: image.extent)]
    )?.outputImage else { return false }
    var pixel = [UInt8](repeating: 255, count: 4)
    context.render(low, toBitmap: &pixel, rowBytes: 4,
                   bounds: CGRect(x: low.extent.minX, y: low.extent.minY, width: 1, height: 1),
                   format: .RGBA8, colorSpace: nil)
    return pixel[3] < 250
}

var result = picture
if !hasTransparency(picture) {
    let handler = VNImageRequestHandler(ciImage: picture)
    let request = VNGenerateForegroundInstanceMaskRequest()
    do { try handler.perform([request]) } catch { fail("Vision failed: \(error)") }
    guard let found = request.results?.first, !found.allInstances.isEmpty else {
        fail("no object was found in the picture", 3)
    }
    do {
        let cut = try found.generateMaskedImage(
            ofInstances: found.allInstances, from: handler, croppedToInstancesExtent: false)
        result = CIImage(cvPixelBuffer: cut)
    } catch { fail("the object could not be cut out: \(error)") }
}

do {
    try context.writePNGRepresentation(
        of: result, to: URL(fileURLWithPath: args[2]), format: .RGBA8,
        colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!)
} catch { fail("the cutout could not be written: \(error)") }
