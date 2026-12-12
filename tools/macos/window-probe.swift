import CoreGraphics
import Darwin
import Foundation
import ImageIO

func launchProcessTree(_ launchPID: pid_t) -> Set<pid_t> {
    var owners: Set<pid_t> = [launchPID]
    var pending = [launchPID]
    var children = [pid_t](repeating: 0, count: 32)
    while let parent = pending.popLast() {
        var count: Int
        while true {
            count = children.withUnsafeMutableBufferPointer { buffer in
                Int(proc_listchildpids(parent, buffer.baseAddress,
                                       Int32(buffer.count * MemoryLayout<pid_t>.stride)))
            }
            if count < children.count { break }
            children = [pid_t](repeating: 0, count: children.count * 2)
        }
        for child in children.prefix(max(0, count)) where child > 0 {
            if owners.insert(child).inserted {
                pending.append(child)
            }
        }
    }
    return owners
}

func largestWindow(in windows: [[String: Any]], owners: Set<pid_t>, matching owner: String) -> CGWindowID? {
    var largest: CGWindowID?
    var largestArea: CGFloat = 0
    for window in windows {
        guard let pid = window[kCGWindowOwnerPID as String] as? pid_t,
              owners.contains(pid),
              window[kCGWindowIsOnscreen as String] as? Bool == true,
              window[kCGWindowLayer as String] as? Int == 0,
              let name = window[kCGWindowOwnerName as String] as? String,
              name.range(of: owner, options: .caseInsensitive) != nil,
              let id = window[kCGWindowNumber as String] as? CGWindowID,
              let bounds = window[kCGWindowBounds as String] as? [String: Any],
              let rect = CGRect(dictionaryRepresentation: bounds as CFDictionary) else { continue }
        let area = rect.width * rect.height
        if area > largestArea {
            largest = id
            largestArea = area
        }
    }
    return largest
}

func luma(_ path: String) -> [Double]? {
    let width = 64
    let height = 36
    guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, nil),
          let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
          let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                                  bytesPerRow: width * 4, space: colorSpace,
                                  bitmapInfo: CGBitmapInfo.byteOrder32Big.rawValue |
                                      CGImageAlphaInfo.noneSkipLast.rawValue),
          let pixels = context.data?.assumingMemoryBound(to: UInt8.self) else { return nil }
    context.interpolationQuality = .high
    let rect = CGRect(x: 0, y: 0, width: width, height: height)
    context.clear(rect)
    context.draw(image, in: rect)
    return (0..<(width * height)).map { index in
        let red = Double(pixels[index * 4])
        let green = Double(pixels[index * 4 + 1])
        let blue = Double(pixels[index * 4 + 2])
        return 0.2126 * red + 0.7152 * green + 0.0722 * blue
    }
}

func fail(_ message: String, status: Int32 = 1) -> Never {
    FileHandle.standardError.write(Data("window-probe: \(message)\n".utf8))
    exit(status)
}

#if !WINDOW_PROBE_TEST
switch Array(CommandLine.arguments.dropFirst()) {
case let parts where parts.count == 3 && parts[0] == "find" && !parts[2].isEmpty:
    guard let launchPID = pid_t(parts[1]), launchPID > 0 else { fail("invalid launch PID", status: 2) }
    let owners = launchProcessTree(launchPID)
    let options: CGWindowListOption = [.optionOnScreenOnly, .excludeDesktopElements]
    let windows = CGWindowListCopyWindowInfo(options, kCGNullWindowID) as? [[String: Any]] ?? []
    guard let id = largestWindow(in: windows, owners: owners, matching: parts[2]) else {
        fail("no matching window")
    }
    print(id)
case let parts where parts.count == 3 && parts[0] == "diff":
    guard let first = luma(parts[1]), let second = luma(parts[2]) else { fail("cannot read image") }
    let total = zip(first, second).reduce(0.0) { $0 + abs($1.0 - $1.1) }
    print(total / Double(first.count))
default:
    fail("usage: window-probe find <launch-pid> <owner-substring> | diff <a.png> <b.png>", status: 2)
}
#endif
