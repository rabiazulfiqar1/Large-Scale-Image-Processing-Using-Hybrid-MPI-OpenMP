/* Convert a JPG/PNG/BMP to binary PPM (P6).  Usage: jpg2ppm in.jpg out.ppm
 * Needs stb_image.h next to this file. */

#include <stdio.h>
#define STBI_NO_HDR            /* we only need 8-bit images; avoids needing -lm */
#define STBI_NO_LINEAR
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "Usage: %s in.jpg out.ppm\n", argv[0]);
        return 1;
    }

    int w, h, ch;
    unsigned char *px = stbi_load(argv[1], &w, &h, &ch, 3);
    if (!px) {
        fprintf(stderr, "Cannot load %s\n", argv[1]);
        return 1;
    }

    FILE *f = fopen(argv[2], "wb");
    if (!f) {
        fprintf(stderr, "Cannot write %s\n", argv[2]);
        return 1;
    }
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    fwrite(px, 1, (size_t)w * h * 3, f);
    fclose(f);

    printf("Wrote %s (%d x %d)\n", argv[2], w, h);
    stbi_image_free(px);
    return 0;
}