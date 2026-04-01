#include <Arduino.h>
#include "esp_camera.h"
#include <lemon_quality_inferencing.h>

// ========================================================
// 1. CẤU HÌNH CHÂN CAMERA (FREENOVE ESP32-S3 WROOM)
// ========================================================
#define PWDN_GPIO_NUM -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM 15
#define SIOD_GPIO_NUM 4
#define SIOC_GPIO_NUM 5
#define Y9_GPIO_NUM 16
#define Y8_GPIO_NUM 17
#define Y7_GPIO_NUM 18
#define Y6_GPIO_NUM 12
#define Y5_GPIO_NUM 10
#define Y4_GPIO_NUM 8
#define Y3_GPIO_NUM 9
#define Y2_GPIO_NUM 11
#define VSYNC_GPIO_NUM 6
#define HREF_GPIO_NUM 7
#define PCLK_GPIO_NUM 13

// Con trỏ mảng ảnh (Sẽ được cấp phát vào PSRAM thay vì biến toàn cục)
float *features = NULL;

// ========================================================
// LUỒNG XỬ LÝ AI ĐỘC LẬP (Tránh tràn bộ nhớ Stack)
// ========================================================
void camera_ai_task(void *pvParameters)
{
    while (1)
    {
        // 1. Chụp ảnh
        camera_fb_t *fb = esp_camera_fb_get();
        if (!fb)
        {
            Serial.println("Loi: Khong the chup anh!");
            vTaskDelay(1000 / portTICK_PERIOD_MS);
            continue;
        }

        // 2. Chuyển đổi màu RGB565 -> RGB888 (Đã sửa lỗi Endianness)
        uint8_t *buf = fb->buf;
        bool is_all_black = true;

        for (int i = 0; i < fb->width * fb->height; i++)
        {
            // Ép đúng thứ tự Byte cao và Byte thấp
            uint8_t high_byte = buf[i * 2];
            uint8_t low_byte = buf[i * 2 + 1];
            uint16_t pixel = (high_byte << 8) | low_byte;

            uint8_t r = (pixel >> 11) & 0x1F;
            uint8_t g = (pixel >> 5) & 0x3F;
            uint8_t b = pixel & 0x1F;

            r = (r << 3) | (r >> 2);
            g = (g << 2) | (g >> 4);
            b = (b << 3) | (b >> 2);

            features[i] = (float)((r << 16) | (g << 8) | b);

            if (r > 0 || g > 0 || b > 0)
            {
                is_all_black = false;
            }
        }

        esp_camera_fb_return(fb);

        // Cảnh báo nếu camera không lấy được sáng
        if (is_all_black)
        {
            Serial.println("CANH BAO: Anh chup bi den thui! Kiem tra lai anh sang.");
        }

        // 3. Chuẩn bị tín hiệu đưa vào AI
        signal_t signal;
        int err = numpy::signal_from_buffer(features, EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE, &signal);
        if (err != 0)
        {
            Serial.printf("Loi tao signal: %d\n", err);
            vTaskDelay(1000 / portTICK_PERIOD_MS);
            continue;
        }

        // 4. Chạy suy luận (Inference)
        ei_impulse_result_t result = {0};
        EI_IMPULSE_ERROR res = run_classifier(&signal, &result, false);

        if (res != EI_IMPULSE_OK)
        {
            Serial.printf("Loi khi chay bo phan loai: %d\n", res);
        }
        else
        {
            // 5. In kết quả ra màn hình
            Serial.println("========================================");
            Serial.printf("Thoi gian suy luan: %d ms\n", result.timing.classification);
            Serial.println("Ket qua nhan dien:");

            for (uint16_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++)
            {
                Serial.printf("  %s: %.5f\n", result.classification[i].label, result.classification[i].value);
            }
            Serial.println("========================================\n");
        }

        // Nghỉ 4 giây trước vòng lặp tiếp theo
        vTaskDelay(4000 / portTICK_PERIOD_MS);
    }
}

void setup()
{
    Serial.begin(115200);
    delay(2000); // Bỏ while(!Serial) để mạch không bị treo
    Serial.println("Khoi dong he thong phan loai chanh...");

    // ========================================================
    // KIỂM TRA VÀ CẤP PHÁT BỘ NHỚ PSRAM
    // ========================================================
    if (ESP.getPsramSize() == 0)
    {
        Serial.println("LOI: PSRAM chua duoc bat. Hay kiem tra file platformio.ini!");
        return;
    }

    features = (float *)ps_malloc(EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE * sizeof(float));
    if (!features)
    {
        Serial.println("LOI: Khong du bo nho PSRAM de khoi tao mang AI!");
        return;
    }

    // ========================================================
    // 2. KHỞI TẠO CAMERA
    // ========================================================
    camera_config_t config;
    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer = LEDC_TIMER_0;
    config.pin_d0 = Y2_GPIO_NUM;
    config.pin_d1 = Y3_GPIO_NUM;
    config.pin_d2 = Y4_GPIO_NUM;
    config.pin_d3 = Y5_GPIO_NUM;
    config.pin_d4 = Y6_GPIO_NUM;
    config.pin_d5 = Y7_GPIO_NUM;
    config.pin_d6 = Y8_GPIO_NUM;
    config.pin_d7 = Y9_GPIO_NUM;
    config.pin_xclk = XCLK_GPIO_NUM;
    config.pin_pclk = PCLK_GPIO_NUM;
    config.pin_vsync = VSYNC_GPIO_NUM;
    config.pin_href = HREF_GPIO_NUM;
    config.pin_sccb_sda = SIOD_GPIO_NUM;
    config.pin_sccb_scl = SIOC_GPIO_NUM;
    config.pin_pwdn = PWDN_GPIO_NUM;
    config.pin_reset = RESET_GPIO_NUM;
    config.xclk_freq_hz = 20000000;

    config.pixel_format = PIXFORMAT_RGB565;
    config.frame_size = FRAMESIZE_96X96;
    config.jpeg_quality = 12;
    config.fb_count = 1;

    esp_err_t err = esp_camera_init(&config);
    if (err != ESP_OK)
    {
        Serial.printf("Loi: Khong the khoi tao camera! Ma loi: 0x%x\n", err);
        return;
    }
    Serial.println("Khoi tao camera thanh cong!");
    delay(2000); // Cho camera thời gian làm nóng

    // ========================================================
    // GẮN TASK AI VÀO LÕI 1 ĐỂ CHẠY
    // ========================================================
    xTaskCreatePinnedToCore(
        camera_ai_task,
        "AI_Task",
        1024 * 32, // Cấp 32KB Stack (Cực kỳ rộng rãi để AI chạy)
        NULL,
        1,
        NULL,
        1);
}

void loop()
{
    // Hàm loop chính giờ chỉ cần nghỉ ngơi, mọi việc đã có camera_ai_task lo
    delay(1000);
}