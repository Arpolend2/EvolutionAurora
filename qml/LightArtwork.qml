import QtQuick 2.6

ShaderEffect {
    property variant source
    fragmentShader: "varying highp vec2 qt_TexCoord0;\n" +
                    "uniform sampler2D source;\n" +
                    "uniform lowp float qt_Opacity;\n" +
                    "void main() {\n" +
                    "    lowp vec4 pixel = texture2D(source, qt_TexCoord0);\n" +
                    "    if (pixel.a > 0.0) {\n" +
                    "        lowp vec3 rgb = pixel.rgb / pixel.a;\n" +
                    "        lowp float luminance = dot(rgb, vec3(0.2126, 0.7152, 0.0722));\n" +
                    "        rgb = clamp(rgb + vec3(1.0 - 2.0 * luminance), 0.0, 1.0);\n" +
                    "        pixel.rgb = rgb * pixel.a;\n" +
                    "    }\n" +
                    "    gl_FragColor = pixel * qt_Opacity;\n" +
                    "}"
}
