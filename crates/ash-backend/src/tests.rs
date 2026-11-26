use super::VkError;
use ash::vk;

#[test]
fn device_errors_are_classified_and_displayed() {
    for res in [
        vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
    ] {
        assert_eq!(
            VkError::device("vkQueueSubmit", res),
            VkError::OutOfMemory {
                op: "vkQueueSubmit"
            }
        );
    }
    assert_eq!(
        VkError::device("vkQueueSubmit", vk::Result::ERROR_DEVICE_LOST),
        VkError::DeviceLost {
            op: "vkQueueSubmit"
        }
    );
    assert_eq!(
        VkError::device("vkQueueSubmit", vk::Result::ERROR_UNKNOWN),
        VkError::Device("vkQueueSubmit failed: ERROR_UNKNOWN".to_owned())
    );
    assert_eq!(
        VkError::OutOfMemory {
            op: "vkQueueSubmit"
        }
        .to_string(),
        "vulkan out of memory during vkQueueSubmit; reduce model/batch size or free device memory"
    );
    assert_eq!(
        VkError::DeviceLost {
            op: "vkQueueSubmit"
        }
        .to_string(),
        "vulkan device lost during vkQueueSubmit; recreate the device and retry the operation"
    );
    assert_eq!(
        VkError::Timeout {
            op: "vkWaitForFences"
        }
        .to_string(),
        "vulkan vkWaitForFences timed out; the device may be hung, check for a stuck submission"
    );
}
