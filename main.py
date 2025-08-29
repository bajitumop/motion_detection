import time

import cv2

import scripts
import frame_providers
from scripts.borders import EdgeBasedMotionDetector
from scripts.contrast_enhancer import ContrastEnhancer

from scripts.ros_patent.borders.borders_statistical_algorithm import run_borders_statistical_algorithm
from scripts.ros_patent.lbsp.lbsp_kuwahara_algorithm import lbsp_kuwahara_algorithm
from scripts.sdgd import SDGDMotionDetector
from scripts.shadows import ShadowDetector

skip = 0
grayscale = True


def get_sequenced_frame_file_provider(directory):
    return frame_providers.SequencedFrameFileProvider(directory + '\\input', directory + '\\groundtruth',
                                                      skip,
                                                      grayscale)


# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\badWeather\\blizzard")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\badWeather\\skating")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\badWeather\\snowFall")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\badWeather\\wetSnow")

# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\baseline\\highway")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\baseline\\office")
fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\baseline\\pedestrians")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\baseline\\PETS2006")

# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\cameraJitter\\badminton")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\cameraJitter\\boulevard")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\cameraJitter\\sidewalk")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\cameraJitter\\traffic")

# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\dynamicBackground\\boats")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\dynamicBackground\\canoe")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\dynamicBackground\\fall")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\dynamicBackground\\fountain01")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\dynamicBackground\\fountain02")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\dynamicBackground\\overpass")

# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\intermittentObjectMotion\\abandonedBox")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\intermittentObjectMotion\\parking")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\intermittentObjectMotion\\sofa")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\intermittentObjectMotion\\streetLight")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\intermittentObjectMotion\\tramstop")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\intermittentObjectMotion\\winterDriveway")

# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\lowFramerate\\port_0_17fps")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\lowFramerate\\tramCrossroad_1fps")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\lowFramerate\\tunnelExit_0_35fps")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\lowFramerate\\turnpike_0_5fps")

# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\nightVideos\\bridgeEntry")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\nightVideos\\busyBoulvard")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\nightVideos\\fluidHighway")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\nightVideos\\streetCornerAtNight")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\nightVideos\\tramStation")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\nightVideos\\winterStreet")

# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\PTZ\\continuousPan")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\PTZ\\intermittentPan")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\PTZ\\twoPositionPTZCam")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\PTZ\\zoomInZoomOut")

# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\shadow\\backdoor")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\shadow\\bungalows")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\shadow\\busStation")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\shadow\\copyMachine")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\shadow\\cubicle")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\shadow\\peopleInShade")

# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\thermal\\corridor")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\thermal\\diningRoom")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\thermal\\lakeSide")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\thermal\\library")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\thermal\\park")

# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\turbulence\\turbulence0")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\turbulence\\turbulence1")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\turbulence\\turbulence2")
# fp = get_sequenced_frame_file_provider("C:\\Users\\Oleg\\Desktop\\dataset\\turbulence\\turbulence3")

# fp = frame_providers.VideoFrameProvider('C:\\Users\\Oleg\\Desktop\\Videos\\Video_example.mp4', grayscale)

start_time = time.time()

# scripts.play_video(fp)
# scripts.play_video_show_ground_truth(fp)
# scripts.color_right_half_in_black(fp)
# scripts.run_opencv_background_subtractor(fp)
# scripts.run_kuwahara_filter(fp)
# scripts.run_lbsp_background_history_c_sharp(fp)
# scripts.run_lbsp_interframe_difference(fp)
# scripts.run_bilateral_filter(fp)
# scripts.run_guided_filter(fp)
# scripts.run_custom_filter_left_to_right(fp)
# scripts.run_mean_background_history(fp)
scripts.run_sdgd(fp)
# scripts.run_borders_statistical_algorithm(fp)
# scripts.run_borders_statistical_algorithm_from_begin(fp)
# scripts.process_video_with_lbp(fp, 12, 75, 15, 0.5, 0.365, 'mask')

# edge_detector = EdgeBasedMotionDetector(fp)
# edge_detector.process_video()

# detector = SDGDMotionDetector()
# detector.process_video(fp)

# detector = ShadowDetector(fp)
# detector.run()

# ros_patent
# run_borders_statistical_algorithm(fp)
# lbsp_kuwahara_algorithm(fp)
#
# enhancer = ContrastEnhancer(fp)
# results = enhancer.process_frames()

elapsed_time = time.time() - start_time
print(f'Done. Elapsed time: {elapsed_time:.1f} s')

cv2.destroyAllWindows()
