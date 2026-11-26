"""One sparse spatial Backbone forward, followed by the native eight-codebook AR head."""
from livemgt.inference import single_image_main


def main():
    single_image_main('dimo')


if __name__ == '__main__':
    main()
